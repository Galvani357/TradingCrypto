"""
Collecteur de données temps réel
WebSocket multiplexé optimisé pour données de marché
"""

import asyncio
import websockets
import json
import ccxt
from typing import Dict, List, Optional, Callable, Any, Set
from datetime import datetime, timedelta
from decimal import Decimal
import time
import threading
from collections import defaultdict, deque
import gzip
import zlib

from data_collection.data_structures import (
    Tick, TickType, Candle, CandleStatus, OrderBook, OrderBookLevel,
    market_data_cache
)
from core.message_bus import message_bus
from core.event_types import (
    EventType, MarketDataTickEvent, MarketDataCandleEvent, 
    OrderBookEvent, TradeEvent, SystemErrorEvent, Priority
)
from config.settings import GENERAL_CONFIG, TRADING_CONFIG
from config.exchanges_config import EXCHANGES_MANAGER
from utils.logger import get_logger


class WebSocketConnection:
    """Connexion WebSocket pour un exchange"""
    
    def __init__(self, exchange_name: str, url: str, handler: Callable):
        self.exchange_name = exchange_name
        self.url = url
        self.handler = handler
        self.websocket: Optional[websockets.WebSocketServerProtocol] = None
        self.connected = False
        self.reconnect_count = 0
        self.last_ping = time.time()
        self.subscriptions: Set[str] = set()
        
    async def connect(self):
        """Établit la connexion WebSocket"""
        try:
            self.websocket = await websockets.connect(
                self.url,
                ping_interval=20,
                ping_timeout=10,
                close_timeout=10
            )
            self.connected = True
            self.reconnect_count = 0
            self.last_ping = time.time()
            
        except Exception as e:
            self.connected = False
            raise e
            
    async def disconnect(self):
        """Ferme la connexion"""
        self.connected = False
        if self.websocket:
            await self.websocket.close()
            self.websocket = None
            
    async def send_message(self, message: Dict[str, Any]):
        """Envoie un message"""
        if not self.connected or not self.websocket:
            raise ConnectionError("WebSocket not connected")
            
        await self.websocket.send(json.dumps(message))
        
    async def listen(self):
        """Écoute les messages entrants"""
        while self.connected and self.websocket:
            try:
                message = await asyncio.wait_for(
                    self.websocket.recv(), timeout=30.0
                )
                
                # Décompresse si nécessaire
                if isinstance(message, bytes):
                    try:
                        message = gzip.decompress(message).decode('utf-8')
                    except:
                        try:
                            message = zlib.decompress(message).decode('utf-8')
                        except:
                            message = message.decode('utf-8')
                            
                # Parse JSON
                try:
                    data = json.loads(message)
                    await self.handler(self.exchange_name, data)
                except json.JSONDecodeError:
                    # Message non-JSON (ping/pong, etc.)
                    continue
                    
                self.last_ping = time.time()
                
            except asyncio.TimeoutError:
                # Timeout normal, vérifie la connexion
                if time.time() - self.last_ping > 60:
                    raise ConnectionError("No data received for 60 seconds")
                    
            except websockets.exceptions.ConnectionClosed:
                self.connected = False
                break
                
            except Exception as e:
                if self.connected:  # Évite les logs d'erreur lors d'un arrêt normal
                    raise e


class RealtimeDataCollector:
    """
    Collecteur de données temps réel multiplexé
    Gère les WebSockets pour tous les exchanges configurés
    """
    
    def __init__(self):
        self.logger = get_logger(__name__)
        
        # Configuration
        self._config = GENERAL_CONFIG
        self._trading_config = TRADING_CONFIG
        self._exchanges_config = EXCHANGES_MANAGER
        
        # État
        self._running = False
        self._connections: Dict[str, WebSocketConnection] = {}
        self._connection_tasks: Dict[str, asyncio.Task] = {}
        
        # Subscriptions
        self._subscribed_symbols: Set[str] = set()
        self._subscribed_timeframes: Set[str] = set()
        
        # Message bus
        self._message_bus = message_bus
        
        # Buffers pour agrégation
        self._tick_buffers: Dict[str, deque] = defaultdict(lambda: deque(maxlen=1000))
        self._candle_builders: Dict[str, Dict[str, 'CandleBuilder']] = defaultdict(dict)
        
        # Rate limiting et statistiques
        self._message_stats = {
            "total_messages": 0,
            "messages_per_exchange": defaultdict(int),
            "messages_per_second": 0,
            "last_message_time": None,
            "errors": 0,
            "reconnections": 0
        }
        
        # Performance monitoring
        self._performance_monitor = {
            "avg_latency_ms": 0.0,
            "max_latency_ms": 0.0,
            "messages_processed": 0,
            "last_reset": time.time()
        }
        
        # Handlers spécialisés par exchange
        self._exchange_handlers = {
            "binance": self._handle_binance_message,
            "coinbase": self._handle_coinbase_message,
            "bitget": self._handle_bitget_message
        }
        
    async def start(self):
        """Démarre le collecteur temps réel"""
        if self._running:
            self.logger.warning("Realtime data collector already running")
            return
            
        self.logger.info("Starting realtime data collector...")
        
        try:
            # Initialise les symboles à suivre
            await self._initialize_subscriptions()
            
            # Démarre les connexions WebSocket
            await self._start_websocket_connections()
            
            # Démarre le monitoring
            await self._start_performance_monitoring()
            
            self._running = True
            self.logger.info("Realtime data collector started successfully")
            
        except Exception as e:
            self.logger.error(f"Failed to start realtime data collector: {e}")
            await self.stop()
            raise
            
    async def stop(self):
        """Arrête le collecteur"""
        if not self._running:
            return
            
        self.logger.info("Stopping realtime data collector...")
        self._running = False
        
        # Ferme toutes les connexions
        for connection in self._connections.values():
            await connection.disconnect()
            
        # Annule les tâches de connexion
        for task in self._connection_tasks.values():
            task.cancel()
            
        if self._connection_tasks:
            await asyncio.gather(*self._connection_tasks.values(), return_exceptions=True)
            
        self._connections.clear()
        self._connection_tasks.clear()
        
        self.logger.info("Realtime data collector stopped")
        
    async def _initialize_subscriptions(self):
        """Initialise les subscriptions par défaut"""
        self._subscribed_symbols = set(self._config.TARGET_PAIRS)
        self._subscribed_timeframes = set(self._config.TIMEFRAMES)
        
        # Initialise les builders de bougies
        for symbol in self._subscribed_symbols:
            self._candle_builders[symbol] = {}
            for timeframe in self._subscribed_timeframes:
                self._candle_builders[symbol][timeframe] = CandleBuilder(
                    symbol, timeframe
                )
                
    async def _start_websocket_connections(self):
        """Démarre les connexions WebSocket pour tous les exchanges"""
        for exchange_name in self._config.SUPPORTED_EXCHANGES:
            try:
                if exchange_name not in self._exchanges_config.get_active_exchanges():
                    continue
                    
                await self._start_exchange_connection(exchange_name)
                
            except Exception as e:
                self.logger.error(f"Failed to start connection for {exchange_name}: {e}")
                
    async def _start_exchange_connection(self, exchange_name: str):
        """Démarre la connexion pour un exchange spécifique"""
        config = self._exchanges_config.get_config(exchange_name)
        
        # URL WebSocket
        ws_url = config.websocket_url
        if not ws_url:
            self.logger.warning(f"No WebSocket URL configured for {exchange_name}")
            return
            
        # Crée la connexion
        connection = WebSocketConnection(
            exchange_name,
            ws_url,
            self._handle_websocket_message
        )
        
        self._connections[exchange_name] = connection
        
        # Démarre la tâche de connexion avec auto-reconnexion
        task = asyncio.create_task(
            self._connection_loop(exchange_name, connection)
        )
        self._connection_tasks[exchange_name] = task
        
        self.logger.info(f"Started WebSocket connection for {exchange_name}")
        
    async def _connection_loop(self, exchange_name: str, connection: WebSocketConnection):
        """Boucle de connexion avec auto-reconnexion"""
        while self._running:
            try:
                # Connexion
                self.logger.info(f"Connecting to {exchange_name} WebSocket...")
                await connection.connect()
                
                # Souscription aux streams
                await self._subscribe_to_streams(exchange_name, connection)
                
                self.logger.info(f"Connected to {exchange_name} WebSocket")
                
                # Écoute des messages
                await connection.listen()
                
            except Exception as e:
                self.logger.error(f"WebSocket error for {exchange_name}: {e}")
                
                if connection.connected:
                    await connection.disconnect()
                    
                connection.reconnect_count += 1
                self._message_stats["reconnections"] += 1
                
                if self._running:
                    # Délai de reconnexion exponentiel
                    delay = min(2 ** connection.reconnect_count, 60)
                    self.logger.info(f"Reconnecting to {exchange_name} in {delay}s...")
                    await asyncio.sleep(delay)
                    
    async def _subscribe_to_streams(self, exchange_name: str, connection: WebSocketConnection):
        """Souscrit aux streams de données pour un exchange"""
        if exchange_name == "binance":
            await self._subscribe_binance_streams(connection)
        elif exchange_name == "coinbase":
            await self._subscribe_coinbase_streams(connection)
        elif exchange_name == "bitget":
            await self._subscribe_bitget_streams(connection)
            
    async def _subscribe_binance_streams(self, connection: WebSocketConnection):
        """Souscriptions spécifiques Binance"""
        streams = []
        
        for symbol in self._subscribed_symbols:
            # Normalise le symbole pour Binance (BTCUSDT au lieu de BTC/USDT)
            binance_symbol = symbol.replace('/', '').lower()
            
            # Streams de base
            streams.extend([
                f"{binance_symbol}@ticker",      # Prix et stats 24h
                f"{binance_symbol}@trade",       # Trades individuels
                f"{binance_symbol}@depth20@100ms", # Order book
            ])
            
            # Klines pour les timeframes configurés
            for timeframe in self._subscribed_timeframes:
                binance_tf = self._convert_timeframe_to_binance(timeframe)
                streams.append(f"{binance_symbol}@kline_{binance_tf}")
                
        # Construit l'URL du stream combiné
        stream_url = "/stream?streams=" + "/".join(streams)
        connection.url = connection.url.replace("/ws", stream_url)
        
        self.logger.info(f"Subscribed to {len(streams)} Binance streams")
        
    async def _subscribe_coinbase_streams(self, connection: WebSocketConnection):
        """Souscriptions spécifiques Coinbase"""
        # Coinbase utilise des messages de subscription
        subscribe_message = {
            "type": "subscribe",
            "product_ids": [symbol.replace('/', '-') for symbol in self._subscribed_symbols],
            "channels": [
                "ticker",
                "level2",
                "matches"
            ]
        }
        
        await connection.send_message(subscribe_message)
        
    async def _subscribe_bitget_streams(self, connection: WebSocketConnection):
        """Souscriptions spécifiques Bitget"""
        for symbol in self._subscribed_symbols:
            bitget_symbol = symbol.replace('/', '').upper() + "USDT"
            
            subscribe_msg = {
                "op": "subscribe",
                "args": [
                    f"spot/ticker:{bitget_symbol}",
                    f"spot/trade:{bitget_symbol}",
                    f"spot/depth:{bitget_symbol}"
                ]
            }
            
            await connection.send_message(subscribe_msg)
            
    def _convert_timeframe_to_binance(self, timeframe: str) -> str:
        """Convertit un timeframe au format Binance"""
        mapping = {
            "1s": "1s",
            "1m": "1m", 
            "5m": "5m",
            "15m": "15m",
            "1h": "1h",
            "4h": "4h",
            "1d": "1d"
        }
        return mapping.get(timeframe, "5m")
        
    async def _handle_websocket_message(self, exchange_name: str, data: Dict[str, Any]):
        """Route les messages vers les handlers spécialisés"""
        try:
            start_time = time.time()
            
            # Stats globales
            self._message_stats["total_messages"] += 1
            self._message_stats["messages_per_exchange"][exchange_name] += 1
            self._message_stats["last_message_time"] = datetime.utcnow()
            
            # Route vers le handler spécialisé
            handler = self._exchange_handlers.get(exchange_name)
            if handler:
                await handler(data)
            else:
                self.logger.warning(f"No handler for exchange {exchange_name}")
                
            # Mesure la latency
            processing_time = (time.time() - start_time) * 1000
            self._update_performance_metrics(processing_time)
            
        except Exception as e:
            self.logger.error(f"Error handling message from {exchange_name}: {e}")
            self._message_stats["errors"] += 1
            
    async def _handle_binance_message(self, data: Dict[str, Any]):
        """Handler spécialisé pour les messages Binance"""
        if "stream" not in data or "data" not in data:
            return
            
        stream = data["stream"]
        payload = data["data"]
        
        try:
            if "@ticker" in stream:
                await self._process_binance_ticker(payload)
            elif "@trade" in stream:
                await self._process_binance_trade(payload)
            elif "@depth" in stream:
                await self._process_binance_depth(payload)
            elif "@kline" in stream:
                await self._process_binance_kline(payload)
                
        except Exception as e:
            self.logger.error(f"Error processing Binance {stream}: {e}")
            
    async def _process_binance_ticker(self, data: Dict[str, Any]):
        """Traite les données ticker Binance"""
        symbol = self._normalize_binance_symbol(data["s"])
        
        tick = Tick(
            symbol=symbol,
            timestamp=datetime.fromtimestamp(data["E"] / 1000),
            price=Decimal(data["c"]),  # Close price
            volume=Decimal(data["v"]),  # 24h volume
            bid=Decimal(data["b"]) if "b" in data else None,
            ask=Decimal(data["a"]) if "a" in data else None,
            tick_type=TickType.QUOTE,
            exchange="binance"
        )
        
        # Ajoute au cache et buffer
        market_data_cache.add_tick(tick)
        self._tick_buffers[symbol].append(tick)
        
        # Publie l'événement
        event = MarketDataTickEvent(
            symbol=symbol,
            price=tick.price,
            volume=tick.volume,
            bid=tick.bid,
            ask=tick.ask,
            spread=tick.spread,
            source="realtime_collector"
        )
        
        await self._message_bus.publish(event)
        
    async def _process_binance_trade(self, data: Dict[str, Any]):
        """Traite les données de trade Binance"""
        symbol = self._normalize_binance_symbol(data["s"])
        
        tick = Tick(
            symbol=symbol,
            timestamp=datetime.fromtimestamp(data["T"] / 1000),
            price=Decimal(data["p"]),
            volume=Decimal(data["q"]),
            tick_type=TickType.TRADE,
            trade_id=str(data["t"]),
            exchange="binance"
        )
        
        market_data_cache.add_tick(tick)
        
        # Met à jour les builders de bougies
        for timeframe, builder in self._candle_builders[symbol].items():
            candle = builder.update_with_tick(tick)
            if candle:
                await self._publish_candle_event(candle)
                
        # Publie l'événement de trade
        trade_event = TradeEvent(
            symbol=symbol,
            price=tick.price,
            quantity=tick.volume,
            side="buy" if data["m"] else "sell",  # m = buyer is maker
            trade_id=tick.trade_id,
            source="realtime_collector"
        )
        
        await self._message_bus.publish(trade_event)
        
    async def _process_binance_depth(self, data: Dict[str, Any]):
        """Traite les données d'order book Binance"""
        symbol = self._normalize_binance_symbol(data["s"])
        
        # Construit l'order book
        bids = [
            OrderBookLevel(Decimal(price), Decimal(qty))
            for price, qty in data["bids"]
        ]
        
        asks = [
            OrderBookLevel(Decimal(price), Decimal(qty))
            for price, qty in data["asks"]
        ]
        
        orderbook = OrderBook(
            symbol=symbol,
            timestamp=datetime.fromtimestamp(data["E"] / 1000),
            bids=bids,
            asks=asks,
            exchange="binance"
        )
        
        market_data_cache.add_orderbook(orderbook)
        
        # Publie l'événement
        event = OrderBookEvent(
            symbol=symbol,
            bids=[(float(level.price), float(level.quantity)) for level in bids[:10]],
            asks=[(float(level.price), float(level.quantity)) for level in asks[:10]],
            best_bid=orderbook.best_bid,
            best_ask=orderbook.best_ask,
            spread=orderbook.spread,
            source="realtime_collector"
        )
        
        await self._message_bus.publish(event)
        
    async def _process_binance_kline(self, data: Dict[str, Any]):
        """Traite les données de kline/bougie Binance"""
        kline = data["k"]
        symbol = self._normalize_binance_symbol(kline["s"])
        
        candle = Candle(
            symbol=symbol,
            timeframe=kline["i"],
            open_time=datetime.fromtimestamp(kline["t"] / 1000),
            close_time=datetime.fromtimestamp(kline["T"] / 1000),
            open_price=Decimal(kline["o"]),
            high_price=Decimal(kline["h"]),
            low_price=Decimal(kline["l"]),
            close_price=Decimal(kline["c"]),
            volume=Decimal(kline["v"]),
            quote_volume=Decimal(kline["q"]) if "q" in kline else None,
            trades_count=kline.get("n"),
            status=CandleStatus.CLOSED if kline["x"] else CandleStatus.OPEN,
            exchange="binance"
        )
        
        market_data_cache.add_candle(candle)
        await self._publish_candle_event(candle)
        
    async def _handle_coinbase_message(self, data: Dict[str, Any]):
        """Handler pour les messages Coinbase"""
        message_type = data.get("type")
        
        if message_type == "ticker":
            await self._process_coinbase_ticker(data)
        elif message_type == "l2update":
            await self._process_coinbase_l2update(data)
        elif message_type == "match":
            await self._process_coinbase_match(data)
            
    async def _process_coinbase_ticker(self, data: Dict[str, Any]):
        """Traite les tickers Coinbase"""
        symbol = self._normalize_coinbase_symbol(data["product_id"])
        
        tick = Tick(
            symbol=symbol,
            timestamp=datetime.fromisoformat(data["time"].replace('Z', '+00:00')),
            price=Decimal(data["price"]),
            volume=Decimal(data["volume_24h"]),
            bid=Decimal(data["best_bid"]) if "best_bid" in data else None,
            ask=Decimal(data["best_ask"]) if "best_ask" in data else None,
            tick_type=TickType.QUOTE,
            exchange="coinbase"
        )
        
        market_data_cache.add_tick(tick)
        
        event = MarketDataTickEvent(
            symbol=symbol,
            price=tick.price,
            volume=tick.volume,
            bid=tick.bid,
            ask=tick.ask,
            source="realtime_collector"
        )
        
        await self._message_bus.publish(event)
        
    async def _handle_bitget_message(self, data: Dict[str, Any]):
        """Handler pour les messages Bitget"""
        if "data" not in data:
            return
            
        for item in data["data"]:
            if "ticker" in data.get("arg", ""):
                await self._process_bitget_ticker(item)
            elif "trade" in data.get("arg", ""):
                await self._process_bitget_trade(item)
                
    async def _process_bitget_ticker(self, data: Dict[str, Any]):
        """Traite les tickers Bitget"""
        symbol = self._normalize_bitget_symbol(data["instId"])
        
        tick = Tick(
            symbol=symbol,
            timestamp=datetime.fromtimestamp(int(data["ts"]) / 1000),
            price=Decimal(data["last"]),
            volume=Decimal(data["vol24h"]),
            bid=Decimal(data["bidPx"]) if "bidPx" in data else None,
            ask=Decimal(data["askPx"]) if "askPx" in data else None,
            tick_type=TickType.QUOTE,
            exchange="bitget"
        )
        
        market_data_cache.add_tick(tick)
        
        event = MarketDataTickEvent(
            symbol=symbol,
            price=tick.price,
            volume=tick.volume,
            bid=tick.bid,
            ask=tick.ask,
            source="realtime_collector"
        )
        
        await self._message_bus.publish(event)
        
    def _normalize_binance_symbol(self, binance_symbol: str) -> str:
        """Normalise un symbole Binance vers le format standard"""
        # BTCUSDT -> BTC/USDT
        if binance_symbol.endswith("USDT"):
            base = binance_symbol[:-4]
            return f"{base}/USDT"
        return binance_symbol
        
    def _normalize_coinbase_symbol(self, coinbase_symbol: str) -> str:
        """Normalise un symbole Coinbase vers le format standard"""
        # BTC-USD -> BTC/USD
        return coinbase_symbol.replace("-", "/")
        
    def _normalize_bitget_symbol(self, bitget_symbol: str) -> str:
        """Normalise un symbole Bitget vers le format standard"""
        # BTCUSDT -> BTC/USDT
        if bitget_symbol.endswith("USDT"):
            base = bitget_symbol[:-4]
            return f"{base}/USDT"
        return bitget_symbol
        
    async def _publish_candle_event(self, candle: Candle):
        """Publie un événement de bougie"""
        event = MarketDataCandleEvent(
            symbol=candle.symbol,
            timeframe=candle.timeframe,
            open_price=candle.open_price,
            high_price=candle.high_price,
            low_price=candle.low_price,
            close_price=candle.close_price,
            volume=candle.volume,
            open_time=candle.open_time,
            close_time=candle.close_time,
            is_closed=(candle.status == CandleStatus.CLOSED),
            source="realtime_collector"
        )
        
        await self._message_bus.publish(event)
        
    def _update_performance_metrics(self, processing_time_ms: float):
        """Met à jour les métriques de performance"""
        self._performance_monitor["messages_processed"] += 1
        
        # Moyenne mobile de la latence
        current_avg = self._performance_monitor["avg_latency_ms"]
        alpha = 0.1  # Facteur de lissage
        self._performance_monitor["avg_latency_ms"] = (
            alpha * processing_time_ms + (1 - alpha) * current_avg
        )
        
        # Latence maximum
        if processing_time_ms > self._performance_monitor["max_latency_ms"]:
            self._performance_monitor["max_latency_ms"] = processing_time_ms
            
    async def _start_performance_monitoring(self):
        """Démarre le monitoring de performance"""
        asyncio.create_task(self._performance_monitor_loop())
        
    async def _performance_monitor_loop(self):
        """Boucle de monitoring des performances"""
        while self._running:
            try:
                await asyncio.sleep(60)  # Toutes les minutes
                
                # Calcule les messages par seconde
                now = time.time()
                elapsed = now - self._performance_monitor["last_reset"]
                
                if elapsed > 0:
                    messages_count = self._performance_monitor["messages_processed"]
                    mps = messages_count / elapsed
                    
                    self._message_stats["messages_per_second"] = mps
                    
                    # Log des stats de performance
                    if messages_count > 0:
                        self.logger.info(
                            f"Performance: {mps:.1f} msg/s, "
                            f"avg latency: {self._performance_monitor['avg_latency_ms']:.2f}ms, "
                            f"max latency: {self._performance_monitor['max_latency_ms']:.2f}ms"
                        )
                        
                    # Reset des compteurs
                    self._performance_monitor["messages_processed"] = 0
                    self._performance_monitor["max_latency_ms"] = 0.0
                    self._performance_monitor["last_reset"] = now
                    
            except Exception as e:
                self.logger.error(f"Error in performance monitor: {e}")
                
    # === MÉTHODES PUBLIQUES ===
    
    async def subscribe_symbol(self, symbol: str):
        """Ajoute un symbole aux subscriptions"""
        if symbol not in self._subscribed_symbols:
            self._subscribed_symbols.add(symbol)
            
            # Initialise les builders de bougies
            self._candle_builders[symbol] = {}
            for timeframe in self._subscribed_timeframes:
                self._candle_builders[symbol][timeframe] = CandleBuilder(
                    symbol, timeframe
                )
                
            # Reconnecte les WebSockets si nécessaire
            if self._running:
                await self._restart_connections()
                
            self.logger.info(f"Subscribed to symbol: {symbol}")
            
    async def unsubscribe_symbol(self, symbol: str):
        """Retire un symbole des subscriptions"""
        if symbol in self._subscribed_symbols:
            self._subscribed_symbols.remove(symbol)
            # Nettoie les builders
            if symbol in self._candle_builders:
                del self._candle_builders[symbol]
            # Nettoie les buffers
            if symbol in self._tick_buffers:
                del self._tick_buffers[symbol]
            if self._running:
                await self._restart_connections()
            self.logger.info(f"Unsubscribed from symbol: {symbol}")
            
    async def _restart_connections(self):
        """Redémarre toutes les connexions WebSocket selon les subscriptions courantes"""
        self.logger.info("Restarting all WebSocket connections...")
        # Arrête toutes les connexions existantes
        for connection in self._connections.values():
            await connection.disconnect()
        for task in self._connection_tasks.values():
            task.cancel()
        if self._connection_tasks:
            await asyncio.gather(*self._connection_tasks.values(), return_exceptions=True)
        self._connections.clear()
        self._connection_tasks.clear()

        # Redémarre les connexions pour tous les exchanges configurés
        await self._start_websocket_connections()
        self.logger.info("All WebSocket connections restarted.")
        
    def get_connection_status(self) -> Dict[str, Any]:
        """Retourne le statut des connexions"""
        status = {}
        
        for exchange_name, connection in self._connections.items():
            status[exchange_name] = {
                "connected": connection.connected,
                "reconnect_count": connection.reconnect_count,
                "last_ping": connection.last_ping,
                "subscriptions": len(connection.subscriptions)
            }
            
        return status
        
    def get_statistics(self) -> Dict[str, Any]:
        """Retourne les statistiques de collecte"""
        stats = self._message_stats.copy()
        stats.update({
            "performance": self._performance_monitor.copy(),
            "connections": self.get_connection_status(),
            "subscribed_symbols": len(self._subscribed_symbols),
            "subscribed_timeframes": len(self._subscribed_timeframes),
            "active_candle_builders": sum(len(builders) for builders in self._candle_builders.values()),
            "cache_usage": market_data_cache.get_memory_usage()
        })
        
        return stats
        
    def is_running(self) -> bool:
        """Vérifie si le collecteur est en cours d'exécution"""
        return self._running


class CandleBuilder:
    """
    Constructeur de bougies à partir de ticks
    Gère la construction temps réel des bougies OHLCV
    """
    
    def __init__(self, symbol: str, timeframe: str):
        self.symbol = symbol
        self.timeframe = timeframe
        self.current_candle: Optional[Candle] = None
        
        # Calcule la durée du timeframe
        self.timeframe_delta = self._parse_timeframe(timeframe)
        
    def _parse_timeframe(self, timeframe: str) -> timedelta:
        """Parse un timeframe en timedelta"""
        if timeframe.endswith('s'):
            return timedelta(seconds=int(timeframe[:-1]))
        elif timeframe.endswith('m'):
            return timedelta(minutes=int(timeframe[:-1]))
        elif timeframe.endswith('h'):
            return timedelta(hours=int(timeframe[:-1]))
        elif timeframe.endswith('d'):
            return timedelta(days=int(timeframe[:-1]))
        else:
            return timedelta(minutes=5)  # Défaut
            
    def update_with_tick(self, tick: Tick) -> Optional[Candle]:
        """
        Met à jour avec un tick et retourne une bougie fermée si applicable
        
        Returns:
            Candle fermée ou None si pas de bougie fermée
        """
        # Calcule le début de la période pour ce tick
        period_start = self._get_period_start(tick.timestamp)
        
        # Si pas de bougie courante ou nouvelle période
        if (not self.current_candle or 
            self.current_candle.open_time != period_start):
            
            # Sauvegarde l'ancienne bougie si elle existe
            old_candle = None
            if self.current_candle:
                old_candle = self.current_candle
                old_candle.status = CandleStatus.CLOSED
                
            # Crée une nouvelle bougie
            self.current_candle = Candle(
                symbol=self.symbol,
                timeframe=self.timeframe,
                open_time=period_start,
                close_time=period_start + self.timeframe_delta,
                open_price=tick.price,
                high_price=tick.price,
                low_price=tick.price,
                close_price=tick.price,
                volume=tick.volume,
                exchange=tick.exchange,
                status=CandleStatus.OPEN
            )
            
            return old_candle
            
        else:
            # Met à jour la bougie courante
            self.current_candle.update_with_tick(tick)
            return None
            
    def _get_period_start(self, timestamp: datetime) -> datetime:
        """Calcule le début de période pour un timestamp"""
        if self.timeframe.endswith('s'):
            seconds = int(self.timeframe[:-1])
            period_seconds = (timestamp.second // seconds) * seconds
            return timestamp.replace(second=period_seconds, microsecond=0)
            
        elif self.timeframe.endswith('m'):
            minutes = int(self.timeframe[:-1])
            period_minutes = (timestamp.minute // minutes) * minutes
            return timestamp.replace(minute=period_minutes, second=0, microsecond=0)
            
        elif self.timeframe.endswith('h'):
            hours = int(self.timeframe[:-1])
            period_hours = (timestamp.hour // hours) * hours
            return timestamp.replace(hour=period_hours, minute=0, second=0, microsecond=0)
            
        elif self.timeframe.endswith('d'):
            return timestamp.replace(hour=0, minute=0, second=0, microsecond=0)
            
        else:
            # Défaut: 5 minutes
            period_minutes = (timestamp.minute // 5) * 5
            return timestamp.replace(minute=period_minutes, second=0, microsecond=0)
            
    def get_current_candle(self) -> Optional[Candle]:
        """Retourne la bougie en cours de construction"""
        return self.current_candle
        
    def force_close_candle(self) -> Optional[Candle]:
        """Force la fermeture de la bougie courante"""
        if self.current_candle:
            self.current_candle.status = CandleStatus.CLOSED
            candle = self.current_candle
            self.current_candle = None
            return candle
        return None
