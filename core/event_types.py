"""
Types d'événements pour l'architecture événementielle
Messages pub/sub pour communication inter-modules
"""

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from datetime import datetime
from typing import Any, Dict, Optional, Union, List
from decimal import Decimal
from enum import Enum
import uuid


class EventType(Enum):
    """Types d'événements du système"""
    
    # Données de marché
    MARKET_DATA_TICK = "market_data_tick"
    MARKET_DATA_CANDLE = "market_data_candle"
    MARKET_DATA_ORDER_BOOK = "market_data_order_book"
    MARKET_DATA_TRADE = "market_data_trade"
    
    # Signaux de trading
    SIGNAL_BUY = "signal_buy"
    SIGNAL_SELL = "signal_sell"
    SIGNAL_HOLD = "signal_hold"
    SIGNAL_CLOSE_POSITION = "signal_close_position"
    
    # Ordres
    ORDER_REQUEST = "order_request"
    ORDER_SUBMITTED = "order_submitted"
    ORDER_FILLED = "order_filled"
    ORDER_CANCELLED = "order_cancelled"
    ORDER_REJECTED = "order_rejected"
    ORDER_PARTIAL_FILL = "order_partial_fill"
    
    # Positions
    POSITION_OPENED = "position_opened"
    POSITION_CLOSED = "position_closed"
    POSITION_UPDATED = "position_updated"
    
    # Gestion des risques
    RISK_LIMIT_EXCEEDED = "risk_limit_exceeded"
    STOP_LOSS_TRIGGERED = "stop_loss_triggered"
    TAKE_PROFIT_TRIGGERED = "take_profit_triggered"
    EMERGENCY_STOP = "emergency_stop"
    
    # Système
    SYSTEM_START = "system_start"
    SYSTEM_STOP = "system_stop"
    SYSTEM_ERROR = "system_error"
    SYSTEM_HEALTH_CHECK = "system_health_check"
    
    # Stratégies
    STRATEGY_LOADED = "strategy_loaded"
    STRATEGY_ACTIVATED = "strategy_activated"
    STRATEGY_DEACTIVATED = "strategy_deactivated"
    STRATEGY_ERROR = "strategy_error"
    
    # Configuration
    CONFIG_UPDATED = "config_updated"
    PARAMETER_CHANGED = "parameter_changed"
    
    # Alertes
    ALERT_INFO = "alert_info"
    ALERT_WARNING = "alert_warning"
    ALERT_ERROR = "alert_error"
    ALERT_CRITICAL = "alert_critical"


class Priority(Enum):
    """Priorité des événements"""
    LOW = 1
    NORMAL = 2
    HIGH = 3
    CRITICAL = 4


@dataclass
class BaseEvent(ABC):
    """Classe de base pour tous les événements"""
    
    event_id: str = field(default_factory=lambda: str(uuid.uuid4()))
    event_type: EventType = field(init=False)
    timestamp: datetime = field(default_factory=datetime.utcnow)
    priority: Priority = Priority.NORMAL
    source: str = "unknown"
    correlation_id: Optional[str] = None
    metadata: Dict[str, Any] = field(default_factory=dict)
    
    def __post_init__(self):
        if not hasattr(self, 'event_type'):
            raise NotImplementedError("event_type must be defined")


# === ÉVÉNEMENTS DE DONNÉES DE MARCHÉ ===

@dataclass
class MarketDataTickEvent(BaseEvent):
    """Événement tick de prix en temps réel"""
    event_type: EventType = EventType.MARKET_DATA_TICK
    
    symbol: str = ""
    price: Decimal = Decimal("0")
    volume: Decimal = Decimal("0")
    bid: Optional[Decimal] = None
    ask: Optional[Decimal] = None
    spread: Optional[Decimal] = None


@dataclass
class MarketDataCandleEvent(BaseEvent):
    """Événement bougie OHLCV"""
    event_type: EventType = EventType.MARKET_DATA_CANDLE
    
    symbol: str = ""
    timeframe: str = ""
    open_price: Decimal = Decimal("0")
    high_price: Decimal = Decimal("0")
    low_price: Decimal = Decimal("0")
    close_price: Decimal = Decimal("0")
    volume: Decimal = Decimal("0")
    open_time: datetime = field(default_factory=datetime.utcnow)
    close_time: datetime = field(default_factory=datetime.utcnow)
    is_closed: bool = False


@dataclass
class OrderBookEvent(BaseEvent):
    """Événement carnet d'ordres"""
    event_type: EventType = EventType.MARKET_DATA_ORDER_BOOK
    
    symbol: str = ""
    bids: List[tuple] = field(default_factory=list)  # [(price, quantity), ...]
    asks: List[tuple] = field(default_factory=list)  # [(price, quantity), ...]
    best_bid: Optional[Decimal] = None
    best_ask: Optional[Decimal] = None
    spread: Optional[Decimal] = None


@dataclass
class TradeEvent(BaseEvent):
    """Événement trade exécuté sur le marché"""
    event_type: EventType = EventType.MARKET_DATA_TRADE
    
    symbol: str = ""
    price: Decimal = Decimal("0")
    quantity: Decimal = Decimal("0")
    side: str = ""  # "buy" ou "sell"
    trade_id: str = ""


# === ÉVÉNEMENTS DE SIGNAUX ===

@dataclass
class SignalEvent(BaseEvent):
    """Classe de base pour les signaux de trading"""
    
    symbol: str = ""
    strategy_name: str = ""
    confidence: float = 0.0  # 0.0 à 1.0
    reason: str = ""
    indicators: Dict[str, Any] = field(default_factory=dict)


@dataclass
class BuySignalEvent(SignalEvent):
    """Signal d'achat"""
    event_type: EventType = EventType.SIGNAL_BUY
    
    suggested_price: Optional[Decimal] = None
    suggested_quantity: Optional[Decimal] = None
    stop_loss: Optional[Decimal] = None
    take_profit: Optional[Decimal] = None


@dataclass
class SellSignalEvent(SignalEvent):
    """Signal de vente"""
    event_type: EventType = EventType.SIGNAL_SELL
    
    suggested_price: Optional[Decimal] = None
    position_id: Optional[str] = None


@dataclass
class HoldSignalEvent(SignalEvent):
    """Signal de maintien"""
    event_type: EventType = EventType.SIGNAL_HOLD


@dataclass
class ClosePositionSignalEvent(SignalEvent):
    """Signal de fermeture de position"""
    event_type: EventType = EventType.SIGNAL_CLOSE_POSITION
    
    position_id: str = ""
    reason: str = ""
    urgency: Priority = Priority.NORMAL


# === ÉVÉNEMENTS D'ORDRES ===

@dataclass
class OrderRequestEvent(BaseEvent):
    """Demande d'exécution d'ordre"""
    event_type: EventType = EventType.ORDER_REQUEST
    
    symbol: str = ""
    side: str = ""  # "buy" ou "sell"
    order_type: str = ""  # "market", "limit", "stop_loss", etc.
    quantity: Decimal = Decimal("0")
    price: Optional[Decimal] = None
    stop_price: Optional[Decimal] = None
    time_in_force: str = "GTC"  # Good Till Cancelled
    strategy_name: str = ""
    position_id: Optional[str] = None


@dataclass
class OrderSubmittedEvent(BaseEvent):
    """Ordre soumis à l'exchange"""
    event_type: EventType = EventType.ORDER_SUBMITTED
    
    order_id: str = ""
    client_order_id: str = ""
    symbol: str = ""
    side: str = ""
    order_type: str = ""
    quantity: Decimal = Decimal("0")
    price: Optional[Decimal] = None
    exchange: str = ""


@dataclass
class OrderFilledEvent(BaseEvent):
    """Ordre complètement exécuté"""
    event_type: EventType = EventType.ORDER_FILLED
    
    order_id: str = ""
    symbol: str = ""
    side: str = ""
    quantity: Decimal = Decimal("0")
    price: Decimal = Decimal("0")
    commission: Decimal = Decimal("0")
    commission_asset: str = ""
    trade_id: str = ""


@dataclass
class OrderCancelledEvent(BaseEvent):
    """Ordre annulé"""
    event_type: EventType = EventType.ORDER_CANCELLED
    
    order_id: str = ""
    reason: str = ""


@dataclass
class OrderRejectedEvent(BaseEvent):
    """Ordre rejeté"""
    event_type: EventType = EventType.ORDER_REJECTED
    
    order_id: str = ""
    reason: str = ""
    error_code: Optional[str] = None


# === ÉVÉNEMENTS DE POSITIONS ===

@dataclass
class PositionEvent(BaseEvent):
    """Classe de base pour les événements de positions"""
    
    position_id: str = ""
    symbol: str = ""
    side: str = ""  # "long" ou "short"
    quantity: Decimal = Decimal("0")
    entry_price: Decimal = Decimal("0")
    current_price: Decimal = Decimal("0")
    unrealized_pnl: Decimal = Decimal("0")
    strategy_name: str = ""


@dataclass
class PositionOpenedEvent(PositionEvent):
    """Position ouverte"""
    event_type: EventType = EventType.POSITION_OPENED


@dataclass
class PositionClosedEvent(PositionEvent):
    """Position fermée"""
    event_type: EventType = EventType.POSITION_CLOSED
    
    exit_price: Decimal = Decimal("0")
    realized_pnl: Decimal = Decimal("0")
    close_reason: str = ""


@dataclass
class PositionUpdatedEvent(PositionEvent):
    """Position mise à jour"""
    event_type: EventType = EventType.POSITION_UPDATED


# === ÉVÉNEMENTS DE RISQUE ===

@dataclass
class RiskEvent(BaseEvent):
    """Classe de base pour les événements de risque"""
    
    risk_type: str = ""
    severity: Priority = Priority.NORMAL
    message: str = ""
    action_required: bool = False


@dataclass
class RiskLimitExceededEvent(RiskEvent):
    """Limite de risque dépassée"""
    event_type: EventType = EventType.RISK_LIMIT_EXCEEDED
    
    limit_type: str = ""
    current_value: float = 0.0
    limit_value: float = 0.0
    percentage_exceeded: float = 0.0


@dataclass
class StopLossTriggeredEvent(RiskEvent):
    """Stop-loss déclenché"""
    event_type: EventType = EventType.STOP_LOSS_TRIGGERED
    
    position_id: str = ""
    symbol: str = ""
    trigger_price: Decimal = Decimal("0")
    current_price: Decimal = Decimal("0")
    loss_amount: Decimal = Decimal("0")


@dataclass
class EmergencyStopEvent(RiskEvent):
    """Arrêt d'urgence du système"""
    event_type: EventType = EventType.EMERGENCY_STOP
    priority: Priority = Priority.CRITICAL
    
    trigger_reason: str = ""
    positions_to_close: List[str] = field(default_factory=list)
    orders_to_cancel: List[str] = field(default_factory=list)


# === ÉVÉNEMENTS SYSTÈME ===

@dataclass
class SystemEvent(BaseEvent):
    """Classe de base pour les événements système"""
    
    component: str = ""
    status: str = ""
    details: Dict[str, Any] = field(default_factory=dict)


@dataclass
class SystemStartEvent(SystemEvent):
    """Démarrage du système"""
    event_type: EventType = EventType.SYSTEM_START


@dataclass
class SystemStopEvent(SystemEvent):
    """Arrêt du système"""
    event_type: EventType = EventType.SYSTEM_STOP


@dataclass
class SystemErrorEvent(SystemEvent):
    """Erreur système"""
    event_type: EventType = EventType.SYSTEM_ERROR
    priority: Priority = Priority.HIGH
    
    error_type: str = ""
    error_message: str = ""
    stack_trace: Optional[str] = None


@dataclass
class HealthCheckEvent(SystemEvent):
    """Vérification de santé du système"""
    event_type: EventType = EventType.SYSTEM_HEALTH_CHECK
    
    cpu_usage: float = 0.0
    memory_usage: float = 0.0
    disk_usage: float = 0.0
    api_latency: float = 0.0
    active_positions: int = 0
    daily_pnl: Decimal = Decimal("0")


# === ÉVÉNEMENTS D'ALERTE ===

@dataclass
class AlertEvent(BaseEvent):
    """Événement d'alerte"""
    
    level: str = "INFO"  # INFO, WARNING, ERROR, CRITICAL
    title: str = ""
    message: str = ""
    component: str = ""
    should_notify: bool = True
    persistent: bool = False


@dataclass
class InfoAlertEvent(AlertEvent):
    """Alerte informative"""
    event_type: EventType = EventType.ALERT_INFO
    level: str = "INFO"


@dataclass
class WarningAlertEvent(AlertEvent):
    """Alerte d'avertissement"""
    event_type: EventType = EventType.ALERT_WARNING
    level: str = "WARNING"
    priority: Priority = Priority.HIGH


@dataclass
class ErrorAlertEvent(AlertEvent):
    """Alerte d'erreur"""
    event_type: EventType = EventType.ALERT_ERROR
    level: str = "ERROR"
    priority: Priority = Priority.HIGH


@dataclass
class CriticalAlertEvent(AlertEvent):
    """Alerte critique"""
    event_type: EventType = EventType.ALERT_CRITICAL
    level: str = "CRITICAL"
    priority: Priority = Priority.CRITICAL
    should_notify: bool = True
    persistent: bool = True


# === UTILITAIRES ===

def create_event_from_dict(event_data: Dict[str, Any]) -> BaseEvent:
    """Crée un événement à partir d'un dictionnaire"""
    event_type_str = event_data.get("event_type")
    if not event_type_str:
        raise ValueError("event_type is required")
    
    try:
        event_type = EventType(event_type_str)
    except ValueError:
        raise ValueError(f"Unknown event type: {event_type_str}")
    
    # Mapping des types d'événements vers les classes
    event_classes = {
        EventType.MARKET_DATA_TICK: MarketDataTickEvent,
        EventType.MARKET_DATA_CANDLE: MarketDataCandleEvent,
        EventType.MARKET_DATA_ORDER_BOOK: OrderBookEvent,
        EventType.MARKET_DATA_TRADE: TradeEvent,
        EventType.SIGNAL_BUY: BuySignalEvent,
        EventType.SIGNAL_SELL: SellSignalEvent,
        EventType.SIGNAL_HOLD: HoldSignalEvent,
        EventType.SIGNAL_CLOSE_POSITION: ClosePositionSignalEvent,
        EventType.ORDER_REQUEST: OrderRequestEvent,
        EventType.ORDER_SUBMITTED: OrderSubmittedEvent,
        EventType.ORDER_FILLED: OrderFilledEvent,
        EventType.ORDER_CANCELLED: OrderCancelledEvent,
        EventType.ORDER_REJECTED: OrderRejectedEvent,
        EventType.POSITION_OPENED: PositionOpenedEvent,
        EventType.POSITION_CLOSED: PositionClosedEvent,
        EventType.POSITION_UPDATED: PositionUpdatedEvent,
        EventType.RISK_LIMIT_EXCEEDED: RiskLimitExceededEvent,
        EventType.STOP_LOSS_TRIGGERED: StopLossTriggeredEvent,
        EventType.EMERGENCY_STOP: EmergencyStopEvent,
        EventType.SYSTEM_START: SystemStartEvent,
        EventType.SYSTEM_STOP: SystemStopEvent,
        EventType.SYSTEM_ERROR: SystemErrorEvent,
        EventType.SYSTEM_HEALTH_CHECK: HealthCheckEvent,
        EventType.ALERT_INFO: InfoAlertEvent,
        EventType.ALERT_WARNING: WarningAlertEvent,
        EventType.ALERT_ERROR: ErrorAlertEvent,
        EventType.ALERT_CRITICAL: CriticalAlertEvent,
    }
    
    event_class = event_classes.get(event_type)
    if not event_class:
        raise ValueError(f"No class defined for event type: {event_type}")
    
    # Retirer event_type du dict car il sera défini par la classe
    event_data_copy = event_data.copy()
    event_data_copy.pop("event_type", None)
    
    return event_class(**event_data_copy)


def serialize_event(event: BaseEvent) -> Dict[str, Any]:
    """Sérialise un événement en dictionnaire"""
    import dataclasses
    import json
    from decimal import Decimal
    
    def decimal_serializer(obj):
        if isinstance(obj, Decimal):
            return float(obj)
        elif isinstance(obj, datetime):
            return obj.isoformat()
        elif isinstance(obj, Enum):
            return obj.value
        raise TypeError(f"Object of type {type(obj)} is not JSON serializable")
    
    event_dict = dataclasses.asdict(event)
    
    # Convertir les types spéciaux
    event_dict["event_type"] = event.event_type.value
    event_dict["priority"] = event.priority.value
    event_dict["timestamp"] = event.timestamp.isoformat()
    
    return event_dict
