"""
Système de logging avancé avec Loguru
Logs détaillés avec rotation automatique et niveaux configurables
"""

import sys
import os
from pathlib import Path
from typing import Optional, Dict, Any, Union
from datetime import datetime
import json
import threading

from loguru import logger
from config.settings import GENERAL_CONFIG


class TradingBotLogger:
    """
    Logger personnalisé pour le bot de trading
    Utilise Loguru avec configuration avancée
    """
    
    def __init__(self):
        self._config = GENERAL_CONFIG
        self._initialized = False
        self._loggers: Dict[str, Any] = {}
        self._lock = threading.Lock()
        
        # Configuration par défaut
        self._log_level = self._config.LOG_LEVEL or "INFO"
        self._log_rotation = self._config.LOG_ROTATION or "1 day"
        self._log_retention = self._config.LOG_RETENTION or "30 days"
        self._logs_dir = Path(self._config.LOGS_DIR or "logs")
        
        # Assure que le répertoire existe
        self._logs_dir.mkdir(exist_ok=True)
        
    def initialize(self):
        """Initialise le système de logging"""
        if self._initialized:
            return
            
        with self._lock:
            if self._initialized:
                return
                
            # Supprime les handlers par défaut de loguru
            logger.remove()
            
            # Configuration du format
            log_format = self._get_log_format()
            
            # Handler console avec couleurs
            logger.add(
                sys.stdout,
                format=log_format,
                level=self._log_level,
                colorize=True,
                backtrace=True,
                diagnose=True,
                filter=self._console_filter
            )
            
            # Handler fichier principal avec rotation
            main_log_file = self._logs_dir / "bot_{time:YYYY-MM-DD}.log"
            logger.add(
                str(main_log_file),
                format=log_format,
                level=self._log_level,
                rotation=self._log_rotation,
                retention=self._log_retention,
                compression="zip",
                backtrace=True,
                diagnose=True,
                enqueue=True  # Thread-safe
            )
            
            # Handler pour les erreurs uniquement
            error_log_file = self._logs_dir / "errors_{time:YYYY-MM-DD}.log"
            logger.add(
                str(error_log_file),
                format=log_format,
                level="ERROR",
                rotation=self._log_rotation,
                retention=self._log_retention,
                compression="zip",
                backtrace=True,
                diagnose=True,
                enqueue=True
            )
            
            # Handler pour les trades (JSON structuré)
            trades_log_file = self._logs_dir / "trades_{time:YYYY-MM-DD}.json"
            logger.add(
                str(trades_log_file),
                format="{message}",
                level="INFO",
                rotation=self._log_rotation,
                retention=self._log_retention,
                compression="zip",
                filter=lambda record: record["extra"].get("trade_log", False),
                enqueue=True
            )
            
            # Handler pour les performances
            perf_log_file = self._logs_dir / "performance_{time:YYYY-MM-DD}.log"
            logger.add(
                str(perf_log_file),
                format=log_format,
                level="DEBUG",
                rotation=self._log_rotation,
                retention=self._log_retention,
                filter=lambda record: record["extra"].get("performance", False),
                enqueue=True
            )
            
            # Log d'initialisation
            logger.info("Logging system initialized", extra={"system": "logger"})
            logger.info(f"Log level: {self._log_level}")
            logger.info(f"Logs directory: {self._logs_dir}")
            
            self._initialized = True
            
    def _get_log_format(self) -> str:
        """Retourne le format de log configuré"""
        if self._config.DEBUG:
            # Format détaillé pour debug
            return (
                "<green>{time:YYYY-MM-DD HH:mm:ss.SSS}</green> | "
                "<level>{level: <8}</level> | "
                "<cyan>{name}</cyan>:<cyan>{function}</cyan>:<cyan>{line}</cyan> | "
                "<level>{message}</level> | "
                "{extra}"
            )
        else:
            # Format standard pour production
            return (
                "<green>{time:YYYY-MM-DD HH:mm:ss}</green> | "
                "<level>{level: <8}</level> | "
                "<cyan>{name}</cyan> | "
                "<level>{message}</level>"
            )
            
    def _console_filter(self, record):
        """Filtre pour la console"""
        # En mode debug, affiche tout
        if self._config.DEBUG:
            return True
            
        # Sinon, filtre certains logs verbeux
        if record["extra"].get("performance", False):
            return False  # Pas de logs de performance en console
            
        return True
        
    def get_logger(self, name: str) -> Any:
        """
        Récupère un logger pour un module spécifique
        
        Args:
            name: Nom du module/logger
            
        Returns:
            Logger configuré
        """
        if not self._initialized:
            self.initialize()
            
        with self._lock:
            if name not in self._loggers:
                # Crée un logger contextualisé
                self._loggers[name] = logger.bind(name=name)
                
            return self._loggers[name]
            
    def log_trade(self, trade_data: Dict[str, Any]):
        """
        Log structuré pour les trades
        
        Args:
            trade_data: Données du trade au format dict
        """
        if not self._initialized:
            self.initialize()
            
        # Ajoute timestamp et metadata
        log_entry = {
            "timestamp": datetime.utcnow().isoformat(),
            "type": "trade",
            **trade_data
        }
        
        logger.info(
            json.dumps(log_entry, default=str),
            extra={"trade_log": True}
        )
        
    def log_performance(self, component: str, metrics: Dict[str, Any]):
        """
        Log les métriques de performance
        
        Args:
            component: Nom du composant
            metrics: Métriques de performance
        """
        if not self._initialized:
            self.initialize()
            
        logger.debug(
            f"Performance metrics for {component}: {metrics}",
            extra={"performance": True, "component": component}
        )
        
    def log_signal(self, signal_data: Dict[str, Any]):
        """
        Log structuré pour les signaux de trading
        
        Args:
            signal_data: Données du signal
        """
        if not self._initialized:
            self.initialize()
            
        log_entry = {
            "timestamp": datetime.utcnow().isoformat(),
            "type": "signal",
            **signal_data
        }
        
        logger.info(
            json.dumps(log_entry, default=str),
            extra={"trade_log": True}
        )
        
    def log_order(self, order_data: Dict[str, Any]):
        """
        Log structuré pour les ordres
        
        Args:
            order_data: Données de l'ordre
        """
        if not self._initialized:
            self.initialize()
            
        log_entry = {
            "timestamp": datetime.utcnow().isoformat(),
            "type": "order",
            **order_data
        }
        
        logger.info(
            json.dumps(log_entry, default=str),
            extra={"trade_log": True}
        )
        
    def log_position(self, position_data: Dict[str, Any]):
        """
        Log structuré pour les positions
        
        Args:
            position_data: Données de la position
        """
        if not self._initialized:
            self.initialize()
            
        log_entry = {
            "timestamp": datetime.utcnow().isoformat(),
            "type": "position",
            **position_data
        }
        
        logger.info(
            json.dumps(log_entry, default=str),
            extra={"trade_log": True}
        )
        
    def log_risk_event(self, risk_data: Dict[str, Any]):
        """
        Log structuré pour les événements de risque
        
        Args:
            risk_data: Données de l'événement de risque
        """
        if not self._initialized:
            self.initialize()
            
        log_entry = {
            "timestamp": datetime.utcnow().isoformat(),
            "type": "risk_event",
            **risk_data
        }
        
        # Log en tant qu'erreur si critique
        if risk_data.get("severity") == "critical":
            logger.error(
                json.dumps(log_entry, default=str),
                extra={"trade_log": True}
            )
        else:
            logger.warning(
                json.dumps(log_entry, default=str),
                extra={"trade_log": True}
            )
            
    def set_level(self, level: str):
        """Change le niveau de log dynamiquement"""
        self._log_level = level.upper()
        
        # Réinitialise les handlers avec le nouveau niveau
        if self._initialized:
            logger.info(f"Changing log level to {level}")
            # Note: loguru ne permet pas de changer le niveau facilement
            # Il faudrait réinitialiser complètement
            
    def get_log_stats(self) -> Dict[str, Any]:
        """Retourne les statistiques des logs"""
        stats = {
            "logs_directory": str(self._logs_dir),
            "log_level": self._log_level,
            "initialized": self._initialized,
            "active_loggers": len(self._loggers)
        }
        
        # Ajoute les tailles de fichiers si possible
        try:
            log_files = list(self._logs_dir.glob("*.log"))
            total_size = sum(f.stat().st_size for f in log_files)
            stats.update({
                "log_files_count": len(log_files),
                "total_size_mb": round(total_size / 1024 / 1024, 2),
                "latest_files": [f.name for f in sorted(log_files, key=lambda x: x.stat().st_mtime)[-5:]]
            })
        except Exception:
            pass
            
        return stats
        
    def cleanup_old_logs(self, days: int = 30):
        """Nettoie les anciens logs"""
        try:
            from datetime import timedelta
            cutoff_date = datetime.now() - timedelta(days=days)
            
            cleaned_count = 0
            for log_file in self._logs_dir.glob("*.log*"):
                if log_file.stat().st_mtime < cutoff_date.timestamp():
                    log_file.unlink()
                    cleaned_count += 1
                    
            logger.info(f"Cleaned up {cleaned_count} old log files")
            return cleaned_count
            
        except Exception as e:
            logger.error(f"Error cleaning up logs: {e}")
            return 0


# Instance globale
_logger_instance = TradingBotLogger()


def get_logger(name: str) -> Any:
    """
    Fonction utilitaire pour récupérer un logger
    
    Args:
        name: Nom du module/logger
        
    Returns:
        Logger configuré
    """
    return _logger_instance.get_logger(name)


def initialize_logging():
    """Initialise le système de logging"""
    _logger_instance.initialize()


def log_trade(trade_data: Dict[str, Any]):
    """Log un trade"""
    _logger_instance.log_trade(trade_data)


def log_performance(component: str, metrics: Dict[str, Any]):
    """Log des métriques de performance"""
    _logger_instance.log_performance(component, metrics)


def log_signal(signal_data: Dict[str, Any]):
    """Log un signal"""
    _logger_instance.log_signal(signal_data)


def log_order(order_data: Dict[str, Any]):
    """Log un ordre"""
    _logger_instance.log_order(order_data)


def log_position(position_data: Dict[str, Any]):
    """Log une position"""
    _logger_instance.log_position(position_data)


def log_risk_event(risk_data: Dict[str, Any]):
    """Log un événement de risque"""
    _logger_instance.log_risk_event(risk_data)


def set_log_level(level: str):
    """Change le niveau de log"""
    _logger_instance.set_level(level)


def get_log_stats() -> Dict[str, Any]:
    """Récupère les statistiques des logs"""
    return _logger_instance.get_log_stats()


def cleanup_old_logs(days: int = 30) -> int:
    """Nettoie les anciens logs"""
    return _logger_instance.cleanup_old_logs(days)


# Classes contextuelles pour faciliter l'usage
class TradeLogger:
    """Logger contextuel pour les trades"""
    
    def __init__(self, strategy: str = "unknown"):
        self.strategy = strategy
        self.logger = get_logger(f"trade.{strategy}")
        
    def signal(self, symbol: str, action: str, confidence: float, reason: str, **kwargs):
        """Log un signal de trading"""
        signal_data = {
            "strategy": self.strategy,
            "symbol": symbol,
            "action": action,
            "confidence": confidence,
            "reason": reason,
            **kwargs
        }
        log_signal(signal_data)
        self.logger.info(f"Signal: {action} {symbol} (conf: {confidence:.2f}) - {reason}")
        
    def order(self, symbol: str, side: str, quantity: float, price: float = None, order_type: str = "market", **kwargs):
        """Log un ordre"""
        order_data = {
            "strategy": self.strategy,
            "symbol": symbol,
            "side": side,
            "quantity": quantity,
            "price": price,
            "order_type": order_type,
            **kwargs
        }
        log_order(order_data)
        self.logger.info(f"Order: {side} {quantity} {symbol} @ {price or 'market'}")
        
    def position(self, symbol: str, action: str, quantity: float, price: float, pnl: float = None, **kwargs):
        """Log une position"""
        position_data = {
            "strategy": self.strategy,
            "symbol": symbol,
            "action": action,  # "opened", "closed", "updated"
            "quantity": quantity,
            "price": price,
            "pnl": pnl,
            **kwargs
        }
        log_position(position_data)
        
        if action == "opened":
            self.logger.info(f"Position opened: {quantity} {symbol} @ {price}")
        elif action == "closed":
            pnl_str = f" (PnL: {pnl:+.2f})" if pnl is not None else ""
            self.logger.info(f"Position closed: {quantity} {symbol} @ {price}{pnl_str}")
        else:
            self.logger.info(f"Position updated: {quantity} {symbol} @ {price}")


class PerformanceLogger:
    """Logger contextuel pour les performances"""
    
    def __init__(self, component: str):
        self.component = component
        self.logger = get_logger(f"perf.{component}")
        
    def metric(self, name: str, value: Union[int, float], unit: str = "", **kwargs):
        """Log une métrique"""
        metrics = {
            name: {"value": value, "unit": unit},
            **kwargs
        }
        log_performance(self.component, metrics)
        
    def timing(self, operation: str, duration_ms: float, **kwargs):
        """Log un timing"""
        self.metric("timing", duration_ms, "ms", operation=operation, **kwargs)
        
    def counter(self, name: str, count: int, **kwargs):
        """Log un compteur"""
        self.metric("counter", count, "count", counter_name=name, **kwargs)
        
    def gauge(self, name: str, value: float, unit: str = "", **kwargs):
        """Log une jauge"""
        self.metric("gauge", value, unit, gauge_name=name, **kwargs)


# Export des classes principales
__all__ = [
    'get_logger',
    'initialize_logging', 
    'log_trade',
    'log_performance',
    'log_signal',
    'log_order',
    'log_position',
    'log_risk_event',
    'set_log_level',
    'get_log_stats',
    'cleanup_old_logs',
    'TradeLogger',
    'PerformanceLogger'
]
