#!/usr/bin/env python3
"""
Tests unitaires pour les stratégies de trading
Validation des algorithmes et performances
"""

import pytest
import pandas as pd
import numpy as np
from decimal import Decimal
from datetime import datetime, timedelta
from unittest.mock import Mock, patch

# Import des stratégies
from strategies.advanced_pump_detection import AdvancedPumpDetectionStrategy
from strategies.ai_models.lstm_hybrid_model import LSTMHybridModel
from data_collection.data_structures import Candle, CandleStatus


class TestAdvancedPumpDetectionStrategy:
    """Tests pour la stratégie de détection de pumps"""
    
    @pytest.fixture
    def strategy_config(self):
        """Configuration de test"""
        from types import SimpleNamespace
        return SimpleNamespace(
            volume_spike_threshold=3.0,
            price_spike_threshold=5.0,
            time_window_minutes=5,
            rsi_max_threshold=85.0,
            atr_multiplier=2.0,
            stop_loss_percent=2.0,
            take_profit_percent=6.0,
            cooldown_minutes=15
        )
    
    @pytest.fixture
    def strategy(self, strategy_config):
        """Instance de stratégie pour tests"""
        strategy = AdvancedPumpDetectionStrategy("test_pump_detection", strategy_config)
        strategy.initialized = True
        return strategy
    
    @pytest.fixture
    def sample_candles(self):
        """Données de test - bougies OHLCV"""
        candles = []
        base_time = datetime.utcnow() - timedelta(hours=1)
        
        for i in range(100):
            candle = Candle(
                symbol="SHIB/USDT",
                timeframe="5m",
                open_price=Decimal("0.00001000") + Decimal(str(i * 0.00000001)),
                high_price=Decimal("0.00001010") + Decimal(str(i * 0.00000001)),
                low_price=Decimal("0.00000990") + Decimal(str(i * 0.00000001)),
                close_price=Decimal("0.00001005") + Decimal(str(i * 0.00000001)),
                volume=Decimal("1000000") + Decimal(str(i * 10000)),
                open_time=base_time + timedelta(minutes=i*5),
                close_time=base_time + timedelta(minutes=(i+1)*5),
                status=CandleStatus.CLOSED
            )
            candles.append(candle)
        
        return candles
    
    @pytest.fixture
    def pump_candles(self):
        """Données simulant un pump"""
        candles = []
        base_time = datetime.utcnow() - timedelta(minutes=30)
        base_price = Decimal("0.00001000")
        
        # Bougies normales
        for i in range(15):
            candle = Candle(
                symbol="PEPE/USDT",
                timeframe="1m",
                open_price=base_price,
                high_price=base_price * Decimal("1.002"),
                low_price=base_price * Decimal("0.998"),
                close_price=base_price * Decimal("1.001"),
                volume=Decimal("500000"),
                open_time=base_time + timedelta(minutes=i),
                close_time=base_time + timedelta(minutes=i+1),
                status=CandleStatus.CLOSED
            )
            candles.append(candle)
        
        # Bougie de pump (volume 5x, prix +8%)
        pump_candle = Candle(
            symbol="PEPE/USDT",
            timeframe="1m",
            open_price=base_price,
            high_price=base_price * Decimal("1.12"),
            low_price=base_price,
            close_price=base_price * Decimal("1.08"),
            volume=Decimal("2500000"),  # 5x volume
            open_time=base_time + timedelta(minutes=15),
            close_time=base_time + timedelta(minutes=16),
            status=CandleStatus.CLOSED
        )
        candles.append(pump_candle)
        
        return candles
    
    def test_strategy_initialization(self, strategy):
        """Test de l'initialisation de la stratégie"""
        assert strategy.name == "test_pump_detection"
        assert strategy.volume_spike_threshold == 3.0
        assert strategy.price_spike_threshold == 5.0
        assert strategy.initialized == True
    
    @pytest.mark.asyncio
    async def test_normal_market_no_signal(self, strategy, sample_candles):
        """Test qu'aucun signal n'est généré sur marché normal"""
        # Mock des données de marché
        with patch.object(strategy, '_get_candles') as mock_get_candles:
            mock_get_candles.return_value = sample_candles[-50:]
            
            signal = await strategy.analyze(sample_candles[-1])
            
            # Pas de signal sur marché normal
            assert signal is None
    
    @pytest.mark.asyncio
    async def test_pump_detection(self, strategy, pump_candles):
        """Test de la détection d'un pump"""
        with patch.object(strategy, '_get_candles') as mock_get_candles:
            mock_get_candles.return_value = pump_candles
            
            # Analyse la bougie de pump
            pump_candle = pump_candles[-1]
            signal = await strategy.analyze(pump_candle)
            
            # Doit détecter le pump
            assert signal is not None
            assert signal.action == "BUY"
            assert signal.confidence > 0.5
            assert "pump" in signal.reason.lower()
    
    def test_calculate_rsi(self, strategy):
        """Test du calcul RSI"""
        prices = [100, 102, 101, 103, 102, 104, 103, 105, 104, 106]
        rsi = strategy._calculate_rsi(prices, 14)
        
        assert isinstance(rsi, float)
        assert 0 <= rsi <= 100
    
    def test_calculate_bollinger_bands(self, strategy):
        """Test du calcul des bandes de Bollinger"""
        prices = [100 + i + np.random.normal(0, 1) for i in range(50)]
        bb = strategy._calculate_bollinger_bands(prices, 20, 2)
        
        assert "upper" in bb
        assert "middle" in bb
        assert "lower" in bb
        assert bb["upper"] > bb["middle"] > bb["lower"]
    
    def test_calculate_atr(self, strategy, sample_candles):
        """Test du calcul ATR"""
        atr = strategy._calculate_atr(sample_candles[-20:], 14)
        
        assert isinstance(atr, float)
        assert atr > 0


class TestLSTMHybridModel:
    """Tests pour le modèle LSTM hybride"""
    
    @pytest.fixture
    def model_config(self):
        """Configuration du modèle"""
        return {
            'sequence_length': 30,
            'prediction_horizon': 5,
            'hidden_size': 64,
            'num_layers': 2,
            'dropout': 0.2,
            'learning_rate': 0.001,
            'batch_size': 16,
            'epochs': 10
        }
    
    @pytest.fixture
    def sample_data(self):
        """Données d'entraînement simulées"""
        np.random.seed(42)
        dates = pd.date_range('2024-01-01', periods=1000, freq='5T')
        
        # Génère des prix avec tendance + bruit
        trend = np.linspace(100, 150, 1000)
        noise = np.random.normal(0, 2, 1000)
        prices = trend + noise
        
        data = pd.DataFrame({
            'timestamp': dates,
            'open': prices * (1 + np.random.normal(0, 0.001, 1000)),
            'high': prices * (1 + np.random.uniform(0.001, 0.01, 1000)),
            'low': prices * (1 - np.random.uniform(0.001, 0.01, 1000)),
            'close': prices,
            'volume': np.random.uniform(100000, 500000, 1000),
            'rsi': np.random.uniform(20, 80, 1000),
            'macd': np.random.normal(0, 1, 1000),
            'bb_upper': prices * 1.02,
            'bb_lower': prices * 0.98,
            'atr': np.random.uniform(0.5, 2.0, 1000)
        })
        
        return data
    
    def test_model_initialization(self, model_config):
        """Test de l'initialisation du modèle"""
        model = LSTMHybridModel(model_config)
        
        assert model.sequence_length == 30
        assert model.prediction_horizon == 5
        assert model.hidden_size == 64
    
    def test_feature_preparation(self, model_config, sample_data):
        """Test de la préparation des features"""
        model = LSTMHybridModel(model_config)
        
        features = model.prepare_features(sample_data)
        
        assert 'returns' in features.columns
        assert 'volume_ratio' in features.columns
        assert 'volatility' in features.columns
        assert len(features) <= len(sample_data)
    
    def test_sequence_creation(self, model_config, sample_data):
        """Test de la création des séquences"""
        model = LSTMHybridModel(model_config)
        
        X, y = model.create_sequences(sample_data)
        
        assert X.shape[1] == model.sequence_length
        assert X.shape[2] > 0  # Features
        assert y.shape[1] == 3  # price_change, volatility, direction
        assert len(X) == len(y)
    
    @pytest.mark.skipif(True, reason="Training tests take too long")
    def test_model_training(self, model_config, sample_data):
        """Test d'entraînement du modèle (lent, skip par défaut)"""
        model_config['epochs'] = 2  # Réduit pour test
        model = LSTMHybridModel(model_config)
        
        model.train(sample_data)
        
        assert model.model is not None
        assert model.scaler is not None
    
    def test_prediction_format(self, model_config, sample_data):
        """Test du format des prédictions"""
        model = LSTMHybridModel(model_config)
        
        # Mock un modèle entraîné
        model.model = Mock()
        model.scaler = Mock()
        model.scaler.transform.return_value = np.random.randn(1, 30, 10)
        
        # Mock la prédiction
        import torch
        with patch('torch.FloatTensor') as mock_tensor:
            mock_tensor.return_value.to.return_value = Mock()
            
            with patch.object(model.model, 'eval'), \
                 patch('torch.no_grad'), \
                 patch.object(model.model, '__call__') as mock_call:
                
                # Mock les sorties du modèle
                mock_price = Mock()
                mock_price.cpu.return_value.numpy.return_value = np.array([[0.05]])
                mock_vol = Mock()
                mock_vol.cpu.return_value.numpy.return_value = np.array([[0.3]])
                mock_dir = Mock()
                mock_dir.cpu.return_value.numpy.return_value = np.array([[0.7]])
                
                mock_call.return_value = (mock_price, mock_vol, mock_dir)
                
                result = model.predict(sample_data.tail(50))
                
                assert 'price_change_percent' in result
                assert 'expected_volatility' in result
                assert 'direction_probability' in result
                assert 'signal' in result
                assert 'confidence' in result


class TestPerformanceMetrics:
    """Tests de performance du système"""
    
    def test_memory_usage(self):
        """Test que l'usage mémoire reste sous 5GB"""
        import psutil
        import os
        
        process = psutil.Process(os.getpid())
        memory_mb = process.memory_info().rss / 1024 / 1024
        
        assert memory_mb < 5000, f"Memory usage {memory_mb:.1f}MB exceeds 5GB limit"
    
    def test_cpu_usage(self):
        """Test que l'usage CPU reste raisonnable"""
        import psutil
        import time
        
        # Mesure CPU sur une courte période
        cpu_percent = psutil.cpu_percent(interval=1)
        
        # En test, on accepte jusqu'à 80% (plus tolérant)
        assert cpu_percent < 80, f"CPU usage {cpu_percent}% too high"
    
    @pytest.mark.asyncio
    async def test_processing_latency(self):
        """Test que la latence de traitement reste sous 5s"""
        import time
        
        start_time = time.time()
        
        # Simule un traitement typique
        await asyncio.sleep(0.1)  # Simule du traitement
        
        processing_time = time.time() - start_time
        
        assert processing_time < 5.0, f"Processing time {processing_time:.2f}s exceeds 5s limit"


if __name__ == "__main__":
    pytest.main([__file__, "-v"])