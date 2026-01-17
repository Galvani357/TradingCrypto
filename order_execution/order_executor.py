"""
Exécuteur d'ordres principal
Gestion de l'exécution des ordres sur les exchanges
"""

import asyncio
import ccxt
import time
from typing import Dict, List, Optional, Any, Union
from datetime import datetime, timedelta
from decimal import Decimal, ROUND_HALF_UP
from dataclasses import dataclass
from enum import Enum
import threading
import uuid

from core.message_bus import message_bus
from core.event_types import (
    EventType, OrderRequestEvent, OrderSubmittedEvent, OrderFilledEvent,
    OrderCancelledEvent, OrderRejectedEvent, PositionOpenedEvent, 
    PositionClosedEvent, PositionUpdatedEvent, SystemErrorEvent, Priority
)
from config.exchanges_config import EXCHANGES_MANAGER
from config.settings import TRADING_CONFIG, GENERAL_CONFIG
from order_execution.validation import OrderValidator
from utils.logger import get_logger


class OrderStatus(Enum):
    """Statuts des ordres"""
    PENDING = "pending"
    SUBMITTED = "submitted"
    PARTIALLY_FILLED = "partially_filled"
    FILLED = "filled"
    CANCELLED = "cancelled"
    REJECTED = "rejected"
    EXPIRED = "expired"


class OrderType(Enum):
    """Types d'ordres"""
    MARKET = "market"
    LIMIT = "limit"
    STOP_LOSS = "stop_loss"
    STOP_LIMIT = "stop_limit"
    TRAILING_STOP = "trailing_stop"


@dataclass
class Order:
    """Ordre de trading"""
    id: str
    client_order_id: str
    symbol: str
    side: str  # "buy" ou "sell"
    order_type: OrderType
    quantity: Decimal
    price: Optional[Decimal] = None
    stop_price: Optional[Decimal] = None
    time_in_force: str = "GTC"
    status: OrderStatus = OrderStatus.PENDING
    
    # Métadonnées
    strategy_name: str = ""
    exchange: str = ""
    created_time: datetime = None
    submitted_time: Optional[datetime] = None
    filled_time: Optional[datetime] = None
    
    # Exécution
    filled_quantity: Decimal = Decimal("0")
    average_price: Optional[Decimal] = None
    commission: Decimal = Decimal("0")
    commission_asset: str = ""
    
    # Gestion
    retry_count: int = 0
    max_retries: int = 3
    last_error: Optional[str] = None
    
    def __post_init__(self):
        if self.created_time is None:
            self.created_time = datetime.utcnow()


@dataclass 
class Position:
    """Position de trading"""
    id: str
    symbol: str
    side: str  # "long" ou "short"
    quantity: Decimal
    entry_price: Decimal
    current_price: Decimal
    
    # P&L
    unrealized_pnl: Decimal = Decimal("0")
    realized_pnl: Decimal = Decimal("0")
    
    # Ordres de gestion
    stop_loss_order_id: Optional[str] = None
    take_profit_order_id: Optional[str] = None
    
    # Métadonnées
    strategy_name: str = ""
    exchange: str = ""
    opened_time: datetime = None
    
    def __post_init__(self):
        if self.opened_time is None:
            self.opened_time = datetime.utcnow()


class OrderExecutor:
    """
    Exécuteur d'ordres principal
    Gère l'exécution des ordres sur tous les exchanges configurés
    """
    
    def __init__(self):
        self.logger = get_logger(__name__)
        
        # Configuration
        self._config = TRADING_CONFIG
        self._general_config = GENERAL_CONFIG
        self._exchanges_config = EXCHANGES_MANAGER
        
        # État
        self._running = False
        
        # Exchanges connectés
        self._exchanges: Dict[str, ccxt.Exchange] = {}
        
        # Gestion des ordres
        self._orders: Dict[str, Order] = {}
        self._positions: Dict[str, Position] = {}
        self._pending_orders: List[str] = []
        
        # Validation
        self._validator = OrderValidator()
        
        # Message bus
        self._message_bus = message_bus
        self._subscription_id: Optional[str] = None
        
        # Threading
        self._orders_lock = threading.RLock()
        self._positions_lock = threading.RLock()
        
        # Tâches de monitoring
        self._monitor_task: Optional[asyncio.Task] = None
        
        # Statistiques
        self._stats = {
            "orders_total": 0,
            "orders_filled": 0,
            "orders_cancelled": 0,
            "orders_rejected": 0,
            "positions_opened": 0,
            "positions_closed": 0,
            "total_volume_traded": Decimal("0"),
            "total_fees_paid": Decimal("0"),
            "avg_execution_time_ms": 0.0
        }
        
    async def start(self):
        """Démarre l'exécuteur d'ordres"""
        if self._running:
            self.logger.warning("Order executor already running")
            return
            
        self.logger.info("Starting order executor...")
        
        try:
            # Initialise les exchanges
            await self._initialize_exchanges()
            
            # S'abonne aux demandes d'ordres
            await self._subscribe_to_order_requests()
            
            # Démarre le monitoring
            await self._start_monitoring()
            
            self._running = True
            self.logger.info("Order executor started successfully")
            
        except Exception as e:
            self.logger.error(f"Failed to start order executor: {e}")
            raise
            
    async def stop(self):
        """Arrête l'exécuteur d'ordres"""
        if not self._running:
            return
            
        self.logger.info("Stopping order executor...")
        
        try:
            # Annule les ordres en attente si en mode paper trading
            if self._config.paper_trading:
                await self._cancel_pending_orders()
                
            # Désabonne des événements
            if self._subscription_id:
                self._message_bus.unsubscribe(self._subscription_id)
                
            # Arrête le monitoring
            if self._monitor_task:
                self._monitor_task.cancel()
                
            # Ferme les connexions exchanges
            for exchange in self._exchanges.values():
                if hasattr(exchange, 'close'):
                    await exchange.close()
                    
            self._running = False
            self.logger.info("Order executor stopped")
            
        except Exception as e:
            self.logger.error(f"Error stopping order executor: {e}")
            
    async def _initialize_exchanges(self):
        """Initialise les connexions aux exchanges"""
        for exchange_name in self._general_config.SUPPORTED_EXCHANGES:
            try:
                config = self._exchanges_config.get_config(exchange_name)
                
                # Skip si pas de credentials en paper trading
                if self._config.paper_trading:
                    self.logger.info(f"Paper trading mode: skipping real exchange {exchange_name}")
                    continue
                    
                if not self._exchanges_config.validate_credentials(exchange_name):
                    self.logger.warning(f"No valid credentials for {exchange_name}")
                    continue
                    
                # Crée l'instance CCXT
                exchange_class = getattr(ccxt, exchange_name)
                
                exchange_params = {
                    'apiKey': config.api_key,
                    'secret': config.api_secret,
                    'timeout': 30000,
                    'enableRateLimit': True,
                    'sandbox': config.sandbox
                }
                
                if hasattr(config, 'api_passphrase') and config.api_passphrase:
                    exchange_params['password'] = config.api_passphrase
                    
                exchange = exchange_class(exchange_params)
                
                # Test de connexion
                await self._test_exchange_connection(exchange, exchange_name)
                
                self._exchanges[exchange_name] = exchange
                
                self.logger.info(f"Exchange {exchange_name} connected successfully")
                
            except Exception as e:
                self.logger.error(f"Failed to initialize exchange {exchange_name}: {e}")
                
    async def _test_exchange_connection(self, exchange: ccxt.Exchange, exchange_name: str):
        """Test la connexion à un exchange"""
        try:
            # Test avec balance
            balance = await exchange.fetch_balance()
            self.logger.info(f"Exchange {exchange_name} balance test successful")
            
        except Exception as e:
            self.logger.error(f"Exchange {exchange_name} connection test failed: {e}")
            raise
            
    async def _subscribe_to_order_requests(self):
        """S'abonne aux demandes d'ordres"""
        self._subscription_id = self._message_bus.subscribe(
            self._handle_order_request,
            [EventType.ORDER_REQUEST],
            subscriber_name="order_executor"
        )
        
    async def _handle_order_request(self, event: OrderRequestEvent):
        """Gère une demande d'ordre"""
        try:
            if not self._running:
                return
                
            self.logger.info(f"Received order request: {event.symbol} {event.side} {event.quantity}")
            
            # Crée l'ordre
            order = await self._create_order_from_request(event)
            
            # Valide l'ordre
            validation_result = await self._validator.validate_order(order)
            if not validation_result.valid:
                await self._reject_order(order, validation_result.reason)
                return
                
            # Exécute l'ordre
            await self._execute_order(order)
            
        except Exception as e:
            self.logger.error(f"Error handling order request: {e}")
            
    async def _create_order_from_request(self, event: OrderRequestEvent) -> Order:
        """Crée un ordre à partir d'une demande"""
        order_id = str(uuid.uuid4())
        client_order_id = f"bot_{int(time.time() * 1000)}"
        
        # Détermine le type d'ordre
        order_type = OrderType.MARKET
        if event.order_type == "limit":
            order_type = OrderType.LIMIT
        elif event.order_type == "stop_loss":
            order_type = OrderType.STOP_LOSS
            
        order = Order(
            id=order_id,
            client_order_id=client_order_id,
            symbol=event.symbol,
            side=event.side,
            order_type=order_type,
            quantity=event.quantity,
            price=event.price,
            stop_price=getattr(event, 'stop_price', None),
            time_in_force=getattr(event, 'time_in_force', 'GTC'),
            strategy_name=event.strategy_name,
            exchange=self._get_preferred_exchange(event.symbol)
        )
        
        with self._orders_lock:
            self._orders[order_id] = order
            
        return order
        
    def _get_preferred_exchange(self, symbol: str) -> str:
        """Détermine l'exchange préféré pour un symbole"""
        if self._config.paper_trading:
            return "paper"
            
        # Logique de sélection d'exchange (simplifié)
        if self._exchanges:
            return list(self._exchanges.keys())[0]
        else:
            return self._general_config.DEFAULT_EXCHANGE
            
    async def _execute_order(self, order: Order):
        """Exécute un ordre"""
        try:
            start_time = time.time()
            
            if self._config.paper_trading:
                await self._execute_paper_order(order)
            else:
                await self._execute_real_order(order)
                
            # Statistiques
            execution_time = (time.time() - start_time) * 1000
            self._update_execution_stats(execution_time)
            
        except Exception as e:
            self.logger.error(f"Error executing order {order.id}: {e}")
            order.last_error = str(e)
            order.status = OrderStatus.REJECTED
            
            await self._handle_order_error(order, e)
            
    async def _execute_paper_order(self, order: Order):
        """Exécute un ordre en mode paper trading"""
        try:
            # Simule l'exécution d'ordre
            await asyncio.sleep(0.1)  # Simule la latence
            
            # Obtient le prix de marché actuel
            from ..data_collection.data_structures import market_data_cache
            latest_candle = market_data_cache.get_latest_candle(order.symbol, "5m")
            
            if not latest_candle:
                raise Exception("No market data available for paper trading")
                
            market_price = latest_candle.close_price
            
            # Détermine le prix d'exécution
            if order.order_type == OrderType.MARKET:
                execution_price = market_price
            elif order.order_type == OrderType.LIMIT:
                if order.price:
                    # En paper trading, on assume que les ordres limite sont exécutés
                    execution_price = order.price
                else:
                    execution_price = market_price
            else:
                execution_price = market_price
                
            # Simule les frais
            commission_rate = Decimal("0.001")  # 0.1%
            commission = order.quantity * execution_price * commission_rate
            
            # Met à jour l'ordre
            order.status = OrderStatus.SUBMITTED
            order.submitted_time = datetime.utcnow()
            
            # Publie l'événement de soumission
            await self._publish_order_submitted(order)
            
            # Simule l'exécution
            await asyncio.sleep(0.05)
            
            order.status = OrderStatus.FILLED
            order.filled_time = datetime.utcnow()
            order.filled_quantity = order.quantity
            order.average_price = execution_price
            order.commission = commission
            order.commission_asset = "USDT"
            
            # Publie l'événement d'exécution
            await self._publish_order_filled(order)
            
            # Gère la position
            await self._handle_position_update(order)
            
            # Met à jour les statistiques
            with self._orders_lock:
                self._stats["orders_filled"] += 1
                self._stats["total_volume_traded"] += order.quantity * execution_price
                self._stats["total_fees_paid"] += commission
                
            self.logger.info(
                f"Paper order executed: {order.symbol} {order.side} "
                f"{order.quantity} @ {execution_price}"
            )
            
        except Exception as e:
            self.logger.error(f"Error executing paper order: {e}")
            raise
            
    async def _execute_real_order(self, order: Order):
        """Exécute un ordre réel sur l'exchange"""
        try:
            exchange_name = order.exchange
            if exchange_name not in self._exchanges:
                raise Exception(f"Exchange {exchange_name} not available")
                
            exchange = self._exchanges[exchange_name]
            
            # Prépare les paramètres d'ordre
            order_params = {
                'symbol': order.symbol,
                'type': order.order_type.value,
                'side': order.side,
                'amount': float(order.quantity)
            }
            
            if order.price:
                order_params['price'] = float(order.price)
                
            if order.stop_price:
                order_params['stopPrice'] = float(order.stop_price)
                
            # Soumet l'ordre
            result = await exchange.create_order(**order_params)
            
            # Met à jour l'ordre avec la réponse
            order.id = result['id']
            order.status = OrderStatus.SUBMITTED
            order.submitted_time = datetime.utcnow()
            
            # Publie l'événement de soumission
            await self._publish_order_submitted(order)
            
            # Ajoute à la liste de monitoring
            with self._orders_lock:
                if order.id not in self._pending_orders:
                    self._pending_orders.append(order.id)
                    
            self.logger.info(f"Real order submitted: {order.id} on {exchange_name}")
            
        except Exception as e:
            self.logger.error(f"Error executing real order: {e}")
            raise
            
    async def _handle_position_update(self, order: Order):
        """Met à jour les positions après exécution d'ordre"""
        try:
            with self._positions_lock:
                position_key = f"{order.symbol}_{order.exchange}"
                
                if order.side == "buy":
                    # Ouvre ou augmente une position long
                    if position_key in self._positions:
                        position = self._positions[position_key]
                        
                        # Met à jour la position existante
                        total_cost = (position.quantity * position.entry_price + 
                                    order.filled_quantity * order.average_price)
                        total_quantity = position.quantity + order.filled_quantity
                        
                        position.entry_price = total_cost / total_quantity
                        position.quantity = total_quantity
                        
                        await self._publish_position_updated(position)
                        
                    else:
                        # Nouvelle position long
                        position = Position(
                            id=str(uuid.uuid4()),
                            symbol=order.symbol,
                            side="long",
                            quantity=order.filled_quantity,
                            entry_price=order.average_price,
                            current_price=order.average_price,
                            strategy_name=order.strategy_name,
                            exchange=order.exchange
                        )
                        
                        self._positions[position_key] = position
                        
                        await self._publish_position_opened(position)
                        
                        self._stats["positions_opened"] += 1
                        
                elif order.side == "sell":
                    # Ferme ou réduit une position long
                    if position_key in self._positions:
                        position = self._positions[position_key]
                        
                        if order.filled_quantity >= position.quantity:
                            # Ferme complètement la position
                            realized_pnl = ((order.average_price - position.entry_price) * 
                                          position.quantity)
                            
                            position.realized_pnl = realized_pnl
                            
                            await self._publish_position_closed(position)
                            
                            del self._positions[position_key]
                            self._stats["positions_closed"] += 1
                            
                        else:
                            # Réduit la position
                            position.quantity -= order.filled_quantity
                            realized_pnl = ((order.average_price - position.entry_price) * 
                                          order.filled_quantity)
                            position.realized_pnl += realized_pnl
                            
                            await self._publish_position_updated(position)
                            
        except Exception as e:
            self.logger.error(f"Error handling position update: {e}")
            
    async def _start_monitoring(self):
        """Démarre le monitoring des ordres en cours"""
        if not self._config.paper_trading:
            self._monitor_task = asyncio.create_task(self._monitor_orders())
            
    async def _monitor_orders(self):
        """Surveille les ordres en cours sur les exchanges réels"""
        while self._running:
            try:
                with self._orders_lock:
                    pending_orders = self._pending_orders.copy()
                    
                for order_id in pending_orders:
                    await self._check_order_status(order_id)
                    
                await asyncio.sleep(5)  # Vérifie toutes les 5 secondes
                
            except Exception as e:
                self.logger.error(f"Error in order monitoring: {e}")
                await asyncio.sleep(10)
                
    async def _check_order_status(self, order_id: str):
        """Vérifie le statut d'un ordre sur l'exchange"""
        try:
            with self._orders_lock:
                if order_id not in self._orders:
                    return
                    
                order = self._orders[order_id]
                
            exchange = self._exchanges.get(order.exchange)
            if not exchange:
                return
                
            # Récupère le statut de l'ordre
            order_info = await exchange.fetch_order(order.id, order.symbol)
            
            # Met à jour selon le statut
            if order_info['status'] == 'closed':
                # Ordre complètement exécuté
                order.status = OrderStatus.FILLED
                order.filled_time = datetime.utcnow()
                order.filled_quantity = Decimal(str(order_info['filled']))
                order.average_price = Decimal(str(order_info['average'])) if order_info['average'] else order.price
                order.commission = Decimal(str(order_info['fee']['cost'])) if order_info['fee'] else Decimal("0")
                order.commission_asset = order_info['fee']['currency'] if order_info['fee'] else ""
                
                await self._publish_order_filled(order)
                await self._handle_position_update(order)
                
                # Retire de la surveillance
                with self._orders_lock:
                    if order_id in self._pending_orders:
                        self._pending_orders.remove(order_id)
                        
                self._stats["orders_filled"] += 1
                
            elif order_info['status'] == 'canceled':
                # Ordre annulé
                order.status = OrderStatus.CANCELLED
                
                await self._publish_order_cancelled(order)
                
                with self._orders_lock:
                    if order_id in self._pending_orders:
                        self._pending_orders.remove(order_id)
                        
                self._stats["orders_cancelled"] += 1
                
        except Exception as e:
            self.logger.error(f"Error checking order status {order_id}: {e}")
            
    async def _reject_order(self, order: Order, reason: str):
        """Rejette un ordre"""
        order.status = OrderStatus.REJECTED
        order.last_error = reason
        
        await self._publish_order_rejected(order, reason)
        
        self._stats["orders_rejected"] += 1
        
        self.logger.warning(f"Order rejected: {order.id} - {reason}")
        
    async def _handle_order_error(self, order: Order, error: Exception):
        """Gère les erreurs d'ordre"""
        order.retry_count += 1
        
        if order.retry_count < order.max_retries:
            self.logger.warning(f"Order {order.id} failed, retrying ({order.retry_count}/{order.max_retries})")
            await asyncio.sleep(1)
            await self._execute_order(order)
        else:
            self.logger.error(f"Order {order.id} failed permanently: {error}")
            await self._reject_order(order, f"Max retries exceeded: {str(error)}")
            
    # === PUBLICATION D'ÉVÉNEMENTS ===
    
    async def _publish_order_submitted(self, order: Order):
        """Publie un événement d'ordre soumis"""
        event = OrderSubmittedEvent(
            order_id=order.id,
            client_order_id=order.client_order_id,
            symbol=order.symbol,
            side=order.side,
            order_type=order.order_type.value,
            quantity=order.quantity,
            price=order.price,
            exchange=order.exchange,
            source="order_executor"
        )
        
        await self._message_bus.publish(event)
        
    async def _publish_order_filled(self, order: Order):
        """Publie un événement d'ordre exécuté"""
        event = OrderFilledEvent(
            order_id=order.id,
            symbol=order.symbol,
            side=order.side,
            quantity=order.filled_quantity,
            price=order.average_price,
            commission=order.commission,
            commission_asset=order.commission_asset,
            trade_id=order.id,  # Simplifié
            source="order_executor"
        )
        
        await self._message_bus.publish(event)
        
    async def _publish_order_cancelled(self, order: Order):
        """Publie un événement d'ordre annulé"""
        event = OrderCancelledEvent(
            order_id=order.id,
            reason="Exchange cancellation",
            source="order_executor"
        )
        
        await self._message_bus.publish(event)
        
    async def _publish_order_rejected(self, order: Order, reason: str):
        """Publie un événement d'ordre rejeté"""
        event = OrderRejectedEvent(
            order_id=order.id,
            reason=reason,
            source="order_executor"
        )
        
        await self._message_bus.publish(event)
        
    async def _publish_position_opened(self, position: Position):
        """Publie un événement de position ouverte"""
        event = PositionOpenedEvent(
            position_id=position.id,
            symbol=position.symbol,
            side=position.side,
            quantity=position.quantity,
            entry_price=position.entry_price,
            current_price=position.current_price,
            unrealized_pnl=position.unrealized_pnl,
            strategy_name=position.strategy_name,
            source="order_executor"
        )
        
        await self._message_bus.publish(event)
        
    async def _publish_position_closed(self, position: Position):
        """Publie un événement de position fermée"""
        event = PositionClosedEvent(
            position_id=position.id,
            symbol=position.symbol,
            side=position.side,
            quantity=position.quantity,
            entry_price=position.entry_price,
            current_price=position.current_price,
            unrealized_pnl=position.unrealized_pnl,
            exit_price=position.current_price,
            realized_pnl=position.realized_pnl,
            close_reason="Order execution",
            strategy_name=position.strategy_name,
            source="order_executor"
        )
        
        await self._message_bus.publish(event)
        
    async def _publish_position_updated(self, position: Position):
        """Publie un événement de position mise à jour"""
        event = PositionUpdatedEvent(
            position_id=position.id,
            symbol=position.symbol,
            side=position.side,
            quantity=position.quantity,
            entry_price=position.entry_price,
            current_price=position.current_price,
            unrealized_pnl=position.unrealized_pnl,
            strategy_name=position.strategy_name,
            source="order_executor"
        )
        
        await self._message_bus.publish(event)
        
    # === UTILITAIRES ===
    
    async def _cancel_pending_orders(self):
        """Annule tous les ordres en attente"""
        with self._orders_lock:
            pending_orders = self._pending_orders.copy()
            
        for order_id in pending_orders:
            try:
                await self.cancel_order(order_id)
            except Exception as e:
                self.logger.error(f"Error cancelling order {order_id}: {e}")
                
    def _update_execution_stats(self, execution_time_ms: float):
        """Met à jour les statistiques d'exécution"""
        current_avg = self._stats["avg_execution_time_ms"]
        total_orders = self._stats["orders_total"]
        
        if total_orders == 0:
            self._stats["avg_execution_time_ms"] = execution_time_ms
        else:
            # Moyenne mobile
            alpha = 0.1
            self._stats["avg_execution_time_ms"] = (
                alpha * execution_time_ms + (1 - alpha) * current_avg
            )
            
        self._stats["orders_total"] += 1
        
    # === MÉTHODES PUBLIQUES ===
    
    async def cancel_order(self, order_id: str) -> bool:
        """Annule un ordre"""
        try:
            with self._orders_lock:
                if order_id not in self._orders:
                    return False
                    
                order = self._orders[order_id]
                
            if order.status not in [OrderStatus.SUBMITTED, OrderStatus.PENDING]:
                return False
                
            if self._config.paper_trading:
                # Paper trading: annulation simple
                order.status = OrderStatus.CANCELLED
                await self._publish_order_cancelled(order)
                return True
            else:
                # Real trading: annulation sur l'exchange
                exchange = self._exchanges.get(order.exchange)
                if not exchange:
                    return False
                    
                await exchange.cancel_order(order.id, order.symbol)
                
                order.status = OrderStatus.CANCELLED
                await self._publish_order_cancelled(order)
                
                with self._orders_lock:
                    if order_id in self._pending_orders:
                        self._pending_orders.remove(order_id)
                        
                return True
                
        except Exception as e:
            self.logger.error(f"Error cancelling order {order_id}: {e}")
            return False
            
    def get_order(self, order_id: str) -> Optional[Order]:
        """Récupère un ordre par son ID"""
        with self._orders_lock:
            return self._orders.get(order_id)
            
    def get_position(self, symbol: str, exchange: str = None) -> Optional[Position]:
        """Récupère une position"""
        if exchange is None:
            exchange = self._get_preferred_exchange(symbol)
            
        position_key = f"{symbol}_{exchange}"
        
        with self._positions_lock:
            return self._positions.get(position_key)
            
    def get_all_positions(self) -> List[Position]:
        """Récupère toutes les positions"""
        with self._positions_lock:
            return list(self._positions.values())
            
    def get_all_orders(self, status: Optional[OrderStatus] = None) -> List[Order]:
        """Récupère tous les ordres, filtrés par statut si spécifié"""
        with self._orders_lock:
            orders = list(self._orders.values())
            
        if status:
            orders = [o for o in orders if o.status == status]
            
        return orders
        
    def get_statistics(self) -> Dict[str, Any]:
        """Retourne les statistiques d'exécution"""
        with self._orders_lock, self._positions_lock:
            stats = self._stats.copy()
            stats.update({
                "pending_orders_count": len(self._pending_orders),
                "open_positions_count": len(self._positions),
                "connected_exchanges": list(self._exchanges.keys()),
                "paper_trading": self._config.paper_trading,
                "is_running": self._running
            })
            
        return stats
        
    def is_running(self) -> bool:
        """Vérifie si l'exécuteur fonctionne"""
        return self._running
