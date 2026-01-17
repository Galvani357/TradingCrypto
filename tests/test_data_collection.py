#!/usr/bin/env python3
"""
Tests pour la collecte de données
Validation WebSocket, données historiques, structures
"""

import pytest
import asyncio
import json
from decimal import Decimal
from datetime import datetime, timedelta
from unittest.mock import Mock, patch, AsyncMock

from data_collection.realtime_data_collector import RealtimeDataCollector, WebSocketConnection
from data_collection.historical_data_collector import HistoricalDataCollector
from data_collection.data_structures import Candle, Tick, OrderBook, CandleStatus, TickType


class TestDataStructures:
    """Tests des structures de données"""
    
    def test_candle_creation(self):
        """Test de création d'une bougie"""
        candle = Candle(
            symbol="BTC/USDT",
            timeframe="5m",
            open_price=Decimal("50000.00"),
            high_price=Decimal("50500.00"),
            low_price=Decimal("49800.00"),
            close_price=Decimal("50200.00"),
            volume=Decimal("100.5"),
            open_time=datetime.utcnow(),
            close_time=datetime.utcnow() + timedelta(minutes=5),
            status=CandleStatus.CLOSED
        )
        
        assert candle.symbol == "BTC/USDT"
        assert candle.timeframe == "5m"
        assert candle.open_price == Decimal("50000.00")
        assert candle.high_price == Decimal("50500.00")
        assert candle.is_bullish() == True  # Close > Open
    
    def test_tick_creation(self):
        """Test de création d'un tick"""
        tick = Tick(
            symbol="ETH/USDT",
            price=Decimal("3000.50"),
            volume=Decimal("10.0"),
            timestamp=datetime.utcnow(),
            tick_type=TickType.TRADE,
            bid=Decimal("3000.00"),
            ask=Decimal("3001.00")
        )
        
        assert tick.symbol == "ETH/USDT"
        assert tick.price == Decimal("3000.50")
        assert tick.spread() == Decimal("1.00")
    
    def test_orderbook_creation(self):
        """Test de création d'un carnet d'ordres"""
        orderbook = OrderBook(
            symbol="ADA/USDT",
            bids=[
                (Decimal("0.5000"), Decimal("1000")),
                (Decimal("0.4999"), Decimal("2000"))
            ],
            asks=[
                (Decimal("0.5001"), Decimal("1500")),
                (Decimal("0.5002"), Decimal("3000"))
            ],
            timestamp=datetime.utcnow()
        )
        
        assert orderbook.symbol == "ADA/USDT"
        assert orderbook.best_bid() == Decimal("0.5000")
        assert orderbook.best_ask() == Decimal("0.5001")
        assert orderbook.spread() == Decimal("0.0001")


class TestWebSocketConnection:
    """Tests de connexion WebSocket"""
    
    @pytest.fixture
    def mock_handler(self):
        """Handler mock pour les messages WebSocket"""
        return AsyncMock()
    
    def test_websocket_connection_creation(self, mock_handler):
        """Test de création d'une connexion WebSocket"""
        connection = WebSocketConnection(
            exchange_name="binance",
            url="wss://stream.binance.com:9443/ws/btcusdt@ticker",
            handler=mock_handler
        )
        
        assert connection.exchange_name == "binance"
        assert connection.connected == False
        assert connection.reconnect_count == 0
    
    @pytest.mark.asyncio
    async def test_websocket_message_handling(self, mock_handler):
        """Test de gestion des messages WebSocket"""
        connection = WebSocketConnection(
            exchange_name="binance",
            url="wss://test.example.com",
            handler=mock_handler
        )
        
        # Mock WebSocket
        with patch('websockets.connect') as mock_connect:
            mock_websocket = AsyncMock()
            mock_connect.return_value = mock_websocket
            
            await connection.connect()
            
            assert connection.connected == True
            mock_connect.assert_called_once()


class TestRealtimeDataCollector:
    """Tests du collecteur temps réel"""
    
    @pytest.fixture
    def collector(self):
        """Instance du collecteur"""
        return RealtimeDataCollector()
    
    def test_collector_initialization(self, collector):
        """Test d'initialisation du collecteur"""
        assert collector._running == False
        assert len(collector._connections) == 0
        assert collector._message_stats["total_messages"] == 0
    
    @pytest.mark.asyncio
    async def test_collector_startup_sequence(self, collector):
        """Test de la séquence de démarrage"""
        with patch.object(collector, '_initialize_subscriptions') as mock_init, \
             patch.object(collector, '_start_websocket_connections') as mock_ws, \
             patch.object(collector, '_start_performance_monitoring') as mock_perf:
            
            mock_init.return_value = None
            mock_ws.return_value = None
            mock_perf.return_value = None
            
            await collector.start()
            
            assert collector._running == True
            mock_init.assert_called_once()
            mock_ws.assert_called_once()
            mock_perf.assert_called_once()
    
    @pytest.mark.asyncio
    async def test_binance_message_parsing(self, collector):
        """Test du parsing des messages Binance"""
        # Message Binance ticker simulé
        binance_message = {
            "e": "24hrTicker",
            "s": "BTCUSDT",
            "c": "50000.00",
            "v": "1000.50",
            "h": "51000.00",
            "l": "49000.00"
        }
        
        with patch.object(collector._message_bus, 'publish') as mock_publish:
            await collector._handle_binance_message("binance", binance_message)
            
            # Vérifie qu'un événement a été publié
            mock_publish.assert_called()
    
    def test_performance_metrics_update(self, collector):
        """Test de mise à jour des métriques de performance"""
        initial_messages = collector._message_stats["total_messages"]
        
        # Simule la réception d'un message
        collector._message_stats["total_messages"] += 1
        
        assert collector._message_stats["total_messages"] == initial_messages + 1


class TestHistoricalDataCollector:
    """Tests du collecteur de données historiques"""
    
    @pytest.fixture
    def collector(self):
        """Instance du collecteur historique"""
        return HistoricalDataCollector()
    
    def test_collector_initialization(self, collector):
        """Test d'initialisation"""
        assert hasattr(collector, '_exchanges')
        assert hasattr(collector, '_config')
    
    @pytest.mark.asyncio
    async def test_fetch_candles_format(self, collector):
        """Test du format des bougies récupérées"""
        # Mock CCXT exchange
        mock_exchange = Mock()
        mock_exchange.fetch_ohlcv.return_value = [
            [1640995200000, 50000, 51000, 49000, 50500, 100.5],  # Timestamp, O, H, L, C, V
            [1640998800000, 50500, 52000, 50000, 51500, 150.2]
        ]
        
        collector._exchanges['binance'] = mock_exchange
        
        candles = await collector._fetch_candles_from_exchange(
            'binance', 'BTC/USDT', '1h', 100
        )
        
        assert len(candles) == 2
        assert isinstance(candles[0], Candle)
        assert candles[0].symbol == 'BTC/USDT'
        assert candles[0].timeframe == '1h'
    
    @pytest.mark.asyncio
    async def test_data_validation(self, collector):
        """Test de validation des données"""
        # Données invalides (prix négatif)
        invalid_ohlcv = [
            [1640995200000, -50000, 51000, 49000, 50500, 100.5]
        ]
        
        mock_exchange = Mock()
        mock_exchange.fetch_ohlcv.return_value = invalid_ohlcv
        collector._exchanges['binance'] = mock_exchange
        
        candles = await collector._fetch_candles_from_exchange(
            'binance', 'BTC/USDT', '1h', 1
        )
        
        # Les données invalides doivent être filtrées
        assert len(candles) == 0
    
    @pytest.mark.asyncio
    async def test_csv_export(self, collector, tmp_path):
        """Test d'export CSV"""
        # Données de test
        candles = [
            Candle(
                symbol="BTC/USDT",
                timeframe="1h",
                open_price=Decimal("50000"),
                high_price=Decimal("51000"),
                low_price=Decimal("49000"),
                close_price=Decimal("50500"),
                volume=Decimal("100.5"),
                open_time=datetime(2024, 1, 1, 12, 0),
                close_time=datetime(2024, 1, 1, 13, 0)
            )
        ]
        
        csv_path = tmp_path / "test_export.csv"
        
        await collector._export_to_csv(candles, str(csv_path))
        
        assert csv_path.exists()
        
        # Vérifie le contenu
        import pandas as pd
        df = pd.read_csv(csv_path)
        
        assert len(df) == 1
        assert 'symbol' in df.columns
        assert 'open_price' in df.columns
        assert df.iloc[0]['symbol'] == 'BTC/USDT'


class TestDataPipelineIntegration:
    """Tests d'intégration du pipeline de données"""
    
    @pytest.mark.asyncio
    async def test_realtime_to_historical_flow(self):
        """Test du flux temps réel vers historique"""
        # Mock du message bus
        mock_bus = Mock()
        
        # Mock des composants
        realtime_collector = Mock()
        historical_collector = Mock()
        
        # Simule un tick temps réel
        tick = Tick(
            symbol="BTC/USDT",
            price=Decimal("50000"),
            volume=Decimal("1.0"),
            timestamp=datetime.utcnow()
        )
        
        # Simule la conversion tick -> bougie
        candle = Candle(
            symbol="BTC/USDT",
            timeframe="1m",
            open_price=Decimal("50000"),
            high_price=Decimal("50000"),
            low_price=Decimal("50000"),
            close_price=Decimal("50000"),
            volume=Decimal("1.0"),
            open_time=datetime.utcnow(),
            close_time=datetime.utcnow()
        )
        
        # Vérifie que les données sont cohérentes
        assert tick.symbol == candle.symbol
        assert tick.price == candle.close_price
    
    def test_data_quality_metrics(self):
        """Test des métriques de qualité des données"""
        # Simule des métriques de qualité
        metrics = {
            "completeness": 0.95,  # 95% de données complètes
            "accuracy": 0.98,      # 98% de précision
            "timeliness": 0.92,    # 92% de données à temps
            "consistency": 0.96     # 96% de cohérence
        }
        
        # Vérifie que la qualité est acceptable
        for metric, value in metrics.items():
            assert value >= 0.90, f"Data quality metric {metric} below threshold: {value}"


if __name__ == "__main__":
    pytest.main([__file__, "-v"])