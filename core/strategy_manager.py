"""
Gestionnaire de stratégies de trading
Chargement, activation, gestion des stratégies interchangeables
"""

import asyncio
import importlib
import inspect
import logging
from typing import Dict, List, Optional, Any, Type
from datetime import datetime
from abc import ABC, abstractmethod
from dataclasses import dataclass
import weakref
from decimal import Decimal

from core.message_bus import message_bus
from core.event_types import (
    EventType, BuySignalEvent, SellSignalEvent, HoldSignalEvent,
    MarketDataCandleEvent, MarketDataTickEvent, SystemErrorEvent,
    Priority
)
from config.strategies_config import PUMP_DETECTION_CONFIG
from utils.logger import get_logger


@dataclass
class StrategyInfo:
    """Information sur une stratégie"""
    name: str
    instance: Any
    config: Any
    weight: float = 0.0
    active: bool = False
    loaded_time: datetime = None
    last_signal_time: Optional[datetime] = None
    signal_count: int = 0
    error_count: int = 0
    last_error: Optional[str] = None
    performance_metrics: Dict[str, float] = None
    
    def __post_init__(self):
        if self.loaded_time is None:
            self.loaded_time = datetime.utcnow()
        if self.performance_metrics is None:
            self.performance_metrics = {
                "total_signals": 0,
                "buy_signals": 0,
                "sell_signals": 0,
                "accuracy": 0.0,
                "avg_confidence": 0.0
            }


class BaseStrategy(ABC):
    """Classe de base abstraite pour toutes les stratégies"""
    
    def __init__(self, name: str, config: Any):
        self.name = name
        self.config = config
        self.logger = get_logger(f"strategy.{name}")
        self.active = False
        self.last_data = {}
        
    @abstractmethod
    async def analyze(self, market_data: Any) -> Optional[Dict[str, Any]]:
        """
        Analyse les données de marché et génère un signal
        
        Args:
            market_data: Données de marché (bougie, tick, etc.)
            
        Returns:
            Dict avec signal ou None si pas de signal
            Format: {
                "action": "BUY|SELL|HOLD",
                "confidence": 0.0-1.0,
                "reason": "description",
                "suggested_price": Decimal,
                "stop_loss": Decimal,
                "take_profit": Decimal,
                "indicators": {...}
            }
        """
        pass
        
    @abstractmethod
    async def initialize(self):
        """Initialise la stratégie"""
        pass
        
    async def cleanup(self):
        """Nettoie les ressources de la stratégie"""
        pass
        
    def update_config(self, new_config: Any):
        """Met à jour la configuration"""
        self.config = new_config
        
    def get_required_indicators(self) -> List[str]:
        """Retourne la liste des indicateurs requis"""
        return []
        
    def get_timeframes(self) -> List[str]:
        """Retourne les timeframes requis"""
        return ["5m"]


class StrategyManager:
    """
    Gestionnaire des stratégies de trading
    Charge, active, gère les stratégies de manière dynamique
    """
    
    def __init__(self):
        self.logger = get_logger(__name__)
        
        # Stratégies chargées
        self._strategies: Dict[str, StrategyInfo] = {}
        
        # Configuration
        self._config = self._get_default_config()
        
        # Message bus
        self._message_bus = message_bus
        self._subscription_id = None
        
        # État
        self._running = False
        self._signal_aggregation_enabled = True
        
        # Historique des signaux
        self._signal_history: List[Dict[str, Any]] = []
        self._max_history_size = 1000
        
        # Weights normalisés
        self._normalized_weights: Dict[str, float] = {}
        
        # Performance tracking
        self._performance_tracker = {}
        
    def _get_default_config(self):
        """Configuration par défaut du gestionnaire de stratégies"""
        from types import SimpleNamespace
        return SimpleNamespace(
            active_strategies=["advanced_pump_detection"],
            strategy_weights={
                "advanced_pump_detection": 1.0,
                "dynamic_support_resistance": 0.8,
                "scalping_adaptive": 0.6,
                "mean_reversion_dynamic": 0.7,
                "breakout_volatility": 0.5
            },
            signal_aggregation_enabled=True,
            max_concurrent_signals=5
        )
        
    def get_active_strategies(self):
        """Retourne la liste des stratégies actives configurées"""
        return self._config.active_strategies
        
    def get_config(self, strategy_name: str):
        """Retourne la configuration d'une stratégie"""
        # Retourne la configuration par défaut pour chaque stratégie
        if strategy_name == "advanced_pump_detection":
            return PUMP_DETECTION_CONFIG
        else:
            # Configuration générique pour les autres stratégies
            from types import SimpleNamespace
            return SimpleNamespace(
                volume_spike_threshold=3.0,
                price_spike_threshold=5.0,
                time_window_minutes=5,
                rsi_max_threshold=85.0
            )
            
    def get_strategy_weight(self, strategy_name: str) -> float:
        """Retourne le poids d'une stratégie"""
        return self._config.strategy_weights.get(strategy_name, 1.0)
        
    async def start(self):
        """Démarre le gestionnaire de stratégies"""
        if self._running:
            self.logger.warning("Strategy manager already running")
            return
            
        self.logger.info("Starting strategy manager...")
        self._running = True
        
        try:
            # Charge les stratégies configurées
            await self._load_configured_strategies()
            
            # Active les stratégies
            await self._activate_strategies()
            
            # S'abonne aux données de marché
            await self._subscribe_to_market_data()
            
            # Normalise les poids
            self._normalize_strategy_weights()
            
            self.logger.info(f"Strategy manager started with {len(self._strategies)} strategies")
            
        except Exception as e:
            self.logger.error(f"Failed to start strategy manager: {e}")
            self._running = False
            raise
            
    async def stop(self):
        """Arrête le gestionnaire de stratégies"""
        if not self._running:
            return
            
        self.logger.info("Stopping strategy manager...")
        
        try:
            # Désactive toutes les stratégies
            for strategy_name in list(self._strategies.keys()):
                await self._deactivate_strategy(strategy_name)
                
            # Se désabonne des événements
            if self._subscription_id:
                self._message_bus.unsubscribe(self._subscription_id)
                
            self._running = False
            self.logger.info("Strategy manager stopped")
            
        except Exception as e:
            self.logger.error(f"Error stopping strategy manager: {e}")
            
    async def _load_configured_strategies(self):
        """Charge toutes les stratégies configurées"""
        active_strategies = self.get_active_strategies()
        
        for strategy_name in active_strategies:
            try:
                await self._load_strategy(strategy_name)
            except Exception as e:
                self.logger.error(f"Failed to load strategy {strategy_name}: {e}")
                
    async def _load_strategy(self, strategy_name: str):
        """Charge une stratégie spécifique"""
        self.logger.info(f"Loading strategy: {strategy_name}")
        
        try:
            # Obtient la configuration de la stratégie
            strategy_config_obj = self.get_config(strategy_name)
            
            # Importe dynamiquement la classe de stratégie
            strategy_class = await self._import_strategy_class(strategy_name)
            
            # Crée une instance de la stratégie
            strategy_instance = strategy_class(strategy_name, strategy_config_obj)
            
            # Initialise la stratégie
            await strategy_instance.initialize()
            
            # Crée l'info de stratégie
            strategy_info = StrategyInfo(
                name=strategy_name,
                instance=strategy_instance,
                config=strategy_config_obj,
                weight=self.get_strategy_weight(strategy_name)
            )
            
            self._strategies[strategy_name] = strategy_info
            
            self.logger.info(f"Strategy {strategy_name} loaded successfully")
            
        except Exception as e:
            self.logger.error(f"Failed to load strategy {strategy_name}: {e}")
            raise
            
    async def _import_strategy_class(self, strategy_name: str) -> Type[BaseStrategy]:
        """Importe dynamiquement une classe de stratégie"""
        # Mapping des noms vers les modules
        strategy_modules = {
            "advanced_pump_detection": "strategies.advanced_pump_detection",
            "dynamic_support_resistance": "strategies.dynamic_support_resistance",
            "scalping_adaptive": "strategies.scalping_adaptive",
            "mean_reversion_dynamic": "strategies.mean_reversion_dynamic",
            "breakout_volatility": "strategies.breakout_volatility"
        }
        
        if strategy_name not in strategy_modules:
            raise ValueError(f"Unknown strategy: {strategy_name}")
            
        module_path = strategy_modules[strategy_name]
        
        try:
            # Importe le module
            module = importlib.import_module(module_path)
            # Trouve la classe de stratégie dans le module
            strategy_classes = [
                obj for name, obj in inspect.getmembers(module)
                if inspect.isclass(obj) and issubclass(obj, BaseStrategy) and obj != BaseStrategy
            ]
            if not strategy_classes:
                raise ValueError(f"No strategy class found in {module_path}")
            return strategy_classes[0]  # Première classe trouvée
        except ImportError as e:
            raise ImportError(f"Cannot import strategy module {module_path}: {e}")
            
    async def _activate_strategies(self):
        """Active toutes les stratégies chargées"""
        for strategy_name, strategy_info in self._strategies.items():
            try:
                await self._activate_strategy(strategy_name)
            except Exception as e:
                self.logger.error(f"Failed to activate strategy {strategy_name}: {e}")
                
    async def _activate_strategy(self, strategy_name: str):
        """Active une stratégie spécifique"""
        if strategy_name not in self._strategies:
            raise ValueError(f"Strategy {strategy_name} not loaded")
            
        strategy_info = self._strategies[strategy_name]
        
        if strategy_info.active:
            self.logger.warning(f"Strategy {strategy_name} already active")
            return
            
        try:
            strategy_info.instance.active = True
            strategy_info.active = True
            
            self.logger.info(f"Strategy {strategy_name} activated")
            
        except Exception as e:
            self.logger.error(f"Failed to activate strategy {strategy_name}: {e}")
            raise
            
    async def _deactivate_strategy(self, strategy_name: str):
        """Désactive une stratégie"""
        if strategy_name not in self._strategies:
            return
            
        strategy_info = self._strategies[strategy_name]
        
        try:
            strategy_info.instance.active = False
            strategy_info.active = False
            
            # Nettoie les ressources
            await strategy_info.instance.cleanup()
            
            self.logger.info(f"Strategy {strategy_name} deactivated")
            
        except Exception as e:
            self.logger.error(f"Error deactivating strategy {strategy_name}: {e}")
            
    async def _subscribe_to_market_data(self):
        """S'abonne aux données de marché"""
        self._subscription_id = self._message_bus.subscribe(
            self._handle_market_data,
            [EventType.MARKET_DATA_CANDLE, EventType.MARKET_DATA_TICK],
            subscriber_name="strategy_manager"
        )
        
    async def _handle_market_data(self, event):
        """Gère les événements de données de marché"""
        if not self._running:
            return
            
        try:
            # Traite les données pour chaque stratégie active
            signals = []
            
            for strategy_name, strategy_info in self._strategies.items():
                if not strategy_info.active:
                    continue
                    
                try:
                    # Analyse avec la stratégie
                    signal = await strategy_info.instance.analyze(event)
                    
                    if signal:
                        signal["strategy"] = strategy_name
                        signal["weight"] = strategy_info.weight
                        signal["timestamp"] = datetime.utcnow()
                        signals.append(signal)
                        
                        # Met à jour les statistiques
                        strategy_info.last_signal_time = datetime.utcnow()
                        strategy_info.signal_count += 1
                        strategy_info.performance_metrics["total_signals"] += 1
                        
                        if signal["action"] == "BUY":
                            strategy_info.performance_metrics["buy_signals"] += 1
                        elif signal["action"] == "SELL":
                            strategy_info.performance_metrics["sell_signals"] += 1
                            
                except Exception as e:
                    strategy_info.error_count += 1
                    strategy_info.last_error = str(e)
                    self.logger.error(f"Strategy {strategy_name} analysis error: {e}")
                    
            # Agrège les signaux et publie
            if signals:
                await self._aggregate_and_publish_signals(signals, event)
                
        except Exception as e:
            self.logger.error(f"Error handling market data: {e}")
            
    async def _aggregate_and_publish_signals(self, signals: List[Dict[str, Any]], market_event):
        """Agrège les signaux multiples et publie le signal final"""
        if not self._signal_aggregation_enabled:
            # Publie chaque signal individuellement
            for signal in signals:
                await self._publish_signal(signal, market_event)
            return
            
        # Agrégation par action
        buy_signals = [s for s in signals if s["action"] == "BUY"]
        sell_signals = [s for s in signals if s["action"] == "SELL"]
        
        # Calcule le signal dominant
        final_signal = None
        
        if buy_signals and sell_signals:
            # Conflit - utilise les poids pour départager
            buy_weight = sum(s["weight"] * s["confidence"] for s in buy_signals)
            sell_weight = sum(s["weight"] * s["confidence"] for s in sell_signals)
            
            if buy_weight > sell_weight:
                final_signal = self._create_aggregated_signal(buy_signals, "BUY")
            elif sell_weight > buy_weight:
                final_signal = self._create_aggregated_signal(sell_signals, "SELL")
            # Si égalité, pas de signal
                
        elif buy_signals:
            final_signal = self._create_aggregated_signal(buy_signals, "BUY")
        elif sell_signals:
            final_signal = self._create_aggregated_signal(sell_signals, "SELL")
            
        # Publie le signal final
        if final_signal:
            await self._publish_signal(final_signal, market_event)
            
        # Enregistre tous les signaux dans l'historique
        for signal in signals:
            self._add_to_signal_history(signal, market_event)
            
    def _create_aggregated_signal(self, signals: List[Dict[str, Any]], action: str) -> Dict[str, Any]:
        """Crée un signal agrégé à partir de plusieurs signaux"""
        if not signals:
            return None
            
        # Calcule la confiance pondérée
        total_weight = sum(s["weight"] for s in signals)
        weighted_confidence = sum(
            s["weight"] * s["confidence"] for s in signals
        ) / total_weight if total_weight > 0 else 0
        
        # Combine les raisons
        reasons = [f"{s['strategy']}: {s['reason']}" for s in signals]
        combined_reason = " | ".join(reasons)
        
        # Prix suggéré (moyenne pondérée)
        suggested_prices = [
            s.get("suggested_price") for s in signals 
            if s.get("suggested_price") is not None
        ]
        
        avg_price = None
        if suggested_prices:
            avg_price = sum(suggested_prices) / len(suggested_prices)
            
        # Indicateurs combinés
        combined_indicators = {}
        for signal in signals:
            if "indicators" in signal:
                for key, value in signal["indicators"].items():
                    if key not in combined_indicators:
                        combined_indicators[key] = []
                    combined_indicators[key].append(value)
                    
        return {
            "action": action,
            "confidence": weighted_confidence,
            "reason": combined_reason,
            "suggested_price": avg_price,
            "strategies_count": len(signals),
            "contributing_strategies": [s["strategy"] for s in signals],
            "indicators": combined_indicators,
            "aggregated": True
        }
        
    async def _publish_signal(self, signal: Dict[str, Any], market_event):
        """Publie un signal de trading"""
        try:
            action = signal["action"]
            symbol = getattr(market_event, 'symbol', 'UNKNOWN')
            
            # Prépare les données communes
            common_data = {
                "symbol": symbol,
                "strategy_name": signal.get("strategy", "aggregated"),
                "confidence": signal["confidence"],
                "reason": signal["reason"],
                "indicators": signal.get("indicators", {}),
                "source": "strategy_manager"
            }
            
            # Crée l'événement approprié
            if action == "BUY":
                event = BuySignalEvent(
                    **common_data,
                    suggested_price=signal.get("suggested_price"),
                    stop_loss=signal.get("stop_loss"),
                    take_profit=signal.get("take_profit")
                )
            elif action == "SELL":
                event = SellSignalEvent(
                    **common_data,
                    suggested_price=signal.get("suggested_price")
                )
            else:  # HOLD
                event = HoldSignalEvent(**common_data)
                
            await self._message_bus.publish(event)
            
            self.logger.info(
                f"Published {action} signal for {symbol} "
                f"(confidence: {signal['confidence']:.2f})"
            )
            
        except Exception as e:
            self.logger.error(f"Failed to publish signal: {e}")
            
    def _add_to_signal_history(self, signal: Dict[str, Any], market_event):
        """Ajoute un signal à l'historique"""
        history_entry = {
            "timestamp": datetime.utcnow(),
            "symbol": getattr(market_event, 'symbol', 'UNKNOWN'),
            "signal": signal,
            "market_data": {
                "event_type": market_event.event_type.value,
                "price": getattr(market_event, 'close_price', getattr(market_event, 'price', None))
            }
        }
        
        self._signal_history.append(history_entry)
        
        # Limite la taille de l'historique
        if len(self._signal_history) > self._max_history_size:
            self._signal_history = self._signal_history[-self._max_history_size:]
            
    def _normalize_strategy_weights(self):
        """Normalise les poids des stratégies"""
        total_weight = sum(
            info.weight for info in self._strategies.values() if info.active
        )
        
        if total_weight > 0:
            for strategy_name, strategy_info in self._strategies.items():
                if strategy_info.active:
                    self._normalized_weights[strategy_name] = strategy_info.weight / total_weight
                else:
                    self._normalized_weights[strategy_name] = 0.0
        else:
            # Poids égaux si aucun poids défini
            active_count = sum(1 for info in self._strategies.values() if info.active)
            equal_weight = 1.0 / active_count if active_count > 0 else 0.0
            
            for strategy_name, strategy_info in self._strategies.items():
                self._normalized_weights[strategy_name] = equal_weight if strategy_info.active else 0.0
                
    # === MÉTHODES PUBLIQUES ===
    
    async def add_strategy(self, strategy_name: str, strategy_class: Type[BaseStrategy], config: Any, weight: float = 1.0):
        """Ajoute une nouvelle stratégie dynamiquement"""
        if strategy_name in self._strategies:
            raise ValueError(f"Strategy {strategy_name} already exists")
            
        try:
            # Crée l'instance
            strategy_instance = strategy_class(strategy_name, config)
            await strategy_instance.initialize()
            
            # Crée l'info
            strategy_info = StrategyInfo(
                name=strategy_name,
                instance=strategy_instance,
                config=config,
                weight=weight
            )
            
            self._strategies[strategy_name] = strategy_info
            
            # Active si le manager est en cours d'exécution
            if self._running:
                await self._activate_strategy(strategy_name)
                self._normalize_strategy_weights()
                
            self.logger.info(f"Strategy {strategy_name} added successfully")
            
        except Exception as e:
            self.logger.error(f"Failed to add strategy {strategy_name}: {e}")
            raise
            
    async def remove_strategy(self, strategy_name: str):
        """Supprime une stratégie"""
        if strategy_name not in self._strategies:
            raise ValueError(f"Strategy {strategy_name} not found")
            
        try:
            await self._deactivate_strategy(strategy_name)
            del self._strategies[strategy_name]
            
            self._normalize_strategy_weights()
            
            self.logger.info(f"Strategy {strategy_name} removed")
            
        except Exception as e:
            self.logger.error(f"Failed to remove strategy {strategy_name}: {e}")
            raise
            
    def update_strategy_weight(self, strategy_name: str, new_weight: float):
        """Met à jour le poids d'une stratégie"""
        if strategy_name not in self._strategies:
            raise ValueError(f"Strategy {strategy_name} not found")
            
        self._strategies[strategy_name].weight = new_weight
        self._normalize_strategy_weights()
        
        self.logger.info(f"Strategy {strategy_name} weight updated to {new_weight}")
        
    def update_strategy_config(self, strategy_name: str, new_config: Any):
        """Met à jour la configuration d'une stratégie"""
        if strategy_name not in self._strategies:
            raise ValueError(f"Strategy {strategy_name} not found")
            
        strategy_info = self._strategies[strategy_name]
        strategy_info.instance.update_config(new_config)
        strategy_info.config = new_config
        
        self.logger.info(f"Strategy {strategy_name} configuration updated")
        
    def get_strategy_info(self, strategy_name: str) -> Optional[StrategyInfo]:
        """Récupère les informations d'une stratégie"""
        return self._strategies.get(strategy_name)
        
    def get_all_strategies_info(self) -> Dict[str, StrategyInfo]:
        """Récupère les informations de toutes les stratégies"""
        return self._strategies.copy()
        
    def get_active_strategies(self) -> List[str]:
        """Récupère la liste des stratégies actives"""
        return [
            name for name, info in self._strategies.items() 
            if info.active
        ]
        
    def get_signal_history(self, count: int = 100) -> List[Dict[str, Any]]:
        """Récupère l'historique des signaux"""
        return self._signal_history[-count:]
        
    def get_performance_summary(self) -> Dict[str, Any]:
        """Récupère un résumé des performances"""
        summary = {
            "total_strategies": len(self._strategies),
            "active_strategies": len(self.get_active_strategies()),
            "total_signals": len(self._signal_history),
            "strategies_performance": {}
        }
        
        for name, info in self._strategies.items():
            summary["strategies_performance"][name] = {
                "active": info.active,
                "weight": info.weight,
                "normalized_weight": self._normalized_weights.get(name, 0.0),
                "signal_count": info.signal_count,
                "error_count": info.error_count,
                "last_signal": info.last_signal_time.isoformat() if info.last_signal_time else None,
                "performance_metrics": info.performance_metrics
            }
            
        return summary
        
    def enable_signal_aggregation(self, enabled: bool = True):
        """Active/désactive l'agrégation de signaux"""
        self._signal_aggregation_enabled = enabled
        self.logger.info(f"Signal aggregation {'enabled' if enabled else 'disabled'}")
        
    def is_running(self) -> bool:
        """Vérifie si le gestionnaire est en cours d'exécution"""
        return self._running
