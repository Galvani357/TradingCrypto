"""
Moteur principal du bot de trading
Orchestration de tous les modules avec démarrage séquentiel
"""

import asyncio
import logging
import signal
import sys
import threading
import time
from typing import Dict, List, Optional, Any
from datetime import datetime, timedelta
from enum import Enum
from dataclasses import dataclass
import psutil
import os
from decimal import Decimal
from PyQt6.QtWidgets import QApplication

from core.message_bus import message_bus, MessageBus
from core.event_types import (
    EventType, SystemStartEvent, SystemStopEvent, SystemErrorEvent,
    HealthCheckEvent, EmergencyStopEvent, Priority
)
from config.settings import GENERAL_CONFIG, TRADING_CONFIG
from utils.logger import get_logger


class BotState(Enum):
    """États du bot"""
    STOPPED = "stopped"
    STARTING = "starting"
    RUNNING = "running"
    STOPPING = "stopping"
    ERROR = "error"
    EMERGENCY_STOP = "emergency_stop"


@dataclass
class ModuleInfo:
    """Information sur un module"""
    name: str
    instance: Any
    status: str = "inactive"
    start_time: Optional[datetime] = None
    error_count: int = 0
    last_error: Optional[str] = None
    dependencies: List[str] = None

    def __post_init__(self):
        if self.dependencies is None:
            self.dependencies = []


@dataclass
class SystemHealth:
    """État de santé du système"""
    cpu_usage: float = 0.0
    memory_usage: float = 0.0
    memory_usage_mb: float = 0.0
    disk_usage: float = 0.0
    api_latency: float = 0.0
    active_positions: int = 0
    daily_pnl: Decimal = Decimal("0")
    uptime_seconds: float = 0.0
    last_check: datetime = None

    def __post_init__(self):
        if self.last_check is None:
            self.last_check = datetime.utcnow()


class BotEngine:
    """
    Moteur principal du bot de trading
    Orchestration complète avec démarrage séquentiel
    """

    def __init__(self):
        self._logger = get_logger(__name__)
        self._state = BotState.STOPPED
        self._start_time: Optional[datetime] = None

        # Message bus
        self._message_bus = message_bus

        # Modules gérés
        self._modules: Dict[str, ModuleInfo] = {}
        self._module_load_order = [
            "config_loader",
            "data_collector",
            "strategy_manager",
            "risk_manager",
            "order_executor",
            "dashboard"
        ]

        # Contrôle système
        self._shutdown_event = asyncio.Event()
        self._emergency_stop_triggered = False

        # Monitoring
        self._health_check_task: Optional[asyncio.Task] = None
        self._health_data = SystemHealth()

        # Configuration
        self._config = GENERAL_CONFIG
        self._trading_config = TRADING_CONFIG

        # Threads et locks
        self._main_loop_task: Optional[asyncio.Task] = None
        self._lock = threading.RLock()

        # Statistiques
        self._stats = {
            "total_events_processed": 0,
            "total_trades": 0,
            "total_errors": 0,
            "start_time": None,
            "last_activity": None
        }

        # Gestionnaires de signaux
        self._setup_signal_handlers()

    def _setup_signal_handlers(self):
        """Configure les gestionnaires de signaux système"""
        if sys.platform != "win32":
            # Unix/Linux
            signal.signal(signal.SIGINT, self._signal_handler)
            signal.signal(signal.SIGTERM, self._signal_handler)
        else:
            # Windows
            signal.signal(signal.SIGINT, self._signal_handler)
            signal.signal(signal.SIGBREAK, self._signal_handler)

    def _signal_handler(self, signum, frame):
        """Gestionnaire de signaux pour arrêt graceful"""
        self._logger.info(f"Received signal {signum}, initiating shutdown...")
        asyncio.create_task(self.shutdown())

    async def start(self):
        """Démarre le bot avec séquence ordonnée"""
        if self._state != BotState.STOPPED:
            self._logger.warning(f"Cannot start bot in state: {self._state}")
            return False

        self._logger.info("🚀 Starting Crypto Trading Bot...")
        self._state = BotState.STARTING
        self._start_time = datetime.utcnow()
        self._stats["start_time"] = self._start_time

        try:
            # 1. Démarre le message bus
            await self._start_message_bus()

            # 2. Charge et démarre les modules dans l'ordre
            await self._load_and_start_modules()

            # 3. Démarre le monitoring système
            await self._start_monitoring()

            # 4. Démarre la boucle principale
            await self._start_main_loop()

            # 5. État final
            self._state = BotState.RUNNING

            # Publie l'événement de démarrage
            start_event = SystemStartEvent(
                source="bot_engine",
                component="main",
                status="running",
                details={
                    "start_time": self._start_time.isoformat(),
                    "modules_loaded": len(self._modules),
                    "config": self._config.dict()
                }
            )
            await self._message_bus.publish(start_event)

            self._logger.info("✅ Bot started successfully!")
            return True

        except Exception as e:
            self._logger.error(f"Failed to start bot: {e}")
            self._state = BotState.ERROR
            await self._handle_startup_error(e)
            return False

    async def _start_message_bus(self):
        """Démarre le bus de messages"""
        self._logger.info("Starting message bus...")
        await self._message_bus.start()

        # S'abonne aux événements critiques
        self._message_bus.subscribe(
            self._handle_emergency_stop,
            [EventType.EMERGENCY_STOP],
            Priority.CRITICAL,
            "bot_engine"
        )

        self._message_bus.subscribe(
            self._handle_system_error,
            [EventType.SYSTEM_ERROR],
            Priority.HIGH,
            "bot_engine"
        )

    async def _load_and_start_modules(self):
        """Charge et démarre tous les modules dans l'ordre"""
        self._logger.info("Loading and starting modules...")

        for module_name in self._module_load_order:
            try:
                await self._load_module(module_name)
                await self._start_module(module_name)

                # Petite pause entre les modules
                await asyncio.sleep(0.5)

            except Exception as e:
                self._logger.error(f"Failed to load module {module_name}: {e}")
                raise

    async def _load_module(self, module_name: str):
        """Charge un module spécifique"""
        self._logger.info(f"Loading module: {module_name}")

        # Mapping des modules vers leurs classes
        module_classes = {
            "config_loader": self._create_config_loader,
            "data_collector": self._create_data_collector,
            "strategy_manager": self._create_strategy_manager,
            "risk_manager": self._create_risk_manager,
            "order_executor": self._create_order_executor,
            "dashboard": self._create_dashboard
        }

        if module_name in module_classes:
            try:
                module_instance = await module_classes[module_name]()

                self._modules[module_name] = ModuleInfo(
                    name=module_name,
                    instance=module_instance,
                    status="loaded"
                )

                self._logger.info(f"Module {module_name} loaded successfully")

            except Exception as e:
                self._logger.error(f"Failed to create module {module_name}: {e}")
                raise
        else:
            raise ValueError(f"Unknown module: {module_name}")

    async def _start_module(self, module_name: str):
        """Démarre un module"""
        if module_name not in self._modules:
            raise ValueError(f"Module {module_name} not loaded")

        module_info = self._modules[module_name]

        self._logger.info(f"Starting module: {module_name}")

        try:
            # Vérifie les dépendances
            await self._check_module_dependencies(module_name)

            # Démarre le module
            if hasattr(module_info.instance, 'start'):
                await module_info.instance.start()

            module_info.status = "running"
            module_info.start_time = datetime.utcnow()

            self._logger.info(f"Module {module_name} started successfully")

        except Exception as e:
            module_info.status = "error"
            module_info.error_count += 1
            module_info.last_error = str(e)

            self._logger.error(f"Failed to start module {module_name}: {e}")
            raise

    async def _check_module_dependencies(self, module_name: str):
        """Vérifie que les dépendances d'un module sont satisfaites"""
        module_info = self._modules[module_name]

        for dependency in module_info.dependencies:
            if dependency not in self._modules:
                raise ValueError(f"Dependency {dependency} not loaded for {module_name}")

            dep_module = self._modules[dependency]
            if dep_module.status != "running":
                raise ValueError(f"Dependency {dependency} not running for {module_name}")

    async def _start_monitoring(self):
        """Démarre le monitoring système"""
        self._logger.info("Starting system monitoring...")

        self._health_check_task = asyncio.create_task(self._health_check_loop())

    async def _start_main_loop(self):
        """Démarre la boucle principale"""
        self._logger.info("Starting main loop...")

        self._main_loop_task = asyncio.create_task(self._main_loop())

    async def _main_loop(self):
        """Boucle principale du bot"""
        self._logger.info("Main loop started")

        while self._state == BotState.RUNNING and not self._shutdown_event.is_set():
            try:
                # Vérifie la santé du système
                await self._check_system_health()

                # Vérifie les modules
                await self._check_modules_health()

                # Gère les tâches de maintenance
                await self._run_maintenance_tasks()

                # Attend avant la prochaine itération
                await asyncio.sleep(1.0)

            except Exception as e:
                self._logger.error(f"Main loop error: {e}")
                self._stats["total_errors"] += 1

                # Si trop d'erreurs, déclenche l'arrêt d'urgence
                if self._stats["total_errors"] > 100:
                    await self._trigger_emergency_stop("Too many main loop errors")

        self._logger.info("Main loop stopped")

    async def _health_check_loop(self):
        """Boucle de vérification de santé système"""
        while self._state in [BotState.RUNNING, BotState.STARTING]:
            try:
                await self._update_health_metrics()
                await self._publish_health_event()

                # Vérifie les limites critiques
                await self._check_critical_limits()

                await asyncio.sleep(self._config.TARGET_MONTHLY_ROI or 30)  # Défaut 30s

            except Exception as e:
                self._logger.error(f"Health check error: {e}")
                await asyncio.sleep(60)

    async def _update_health_metrics(self):
        """Met à jour les métriques de santé"""
        try:
            # CPU et mémoire
            process = psutil.Process()
            self._health_data.cpu_usage = process.cpu_percent()

            memory_info = process.memory_info()
            self._health_data.memory_usage_mb = memory_info.rss / 1024 / 1024
            self._health_data.memory_usage = (memory_info.rss / psutil.virtual_memory().total) * 100

            # Disque
            disk_usage = psutil.disk_usage('/')
            self._health_data.disk_usage = (disk_usage.used / disk_usage.total) * 100

            # Uptime
            if self._start_time:
                self._health_data.uptime_seconds = (datetime.utcnow() - self._start_time).total_seconds()

            # Autres métriques (à implémenter avec les modules appropriés)
            # self._health_data.api_latency = await self._measure_api_latency()
            # self._health_data.active_positions = await self._count_active_positions()
            # self._health_data.daily_pnl = await self._calculate_daily_pnl()

            self._health_data.last_check = datetime.utcnow()

        except Exception as e:
            self._logger.error(f"Failed to update health metrics: {e}")

    async def _publish_health_event(self):
        """Publie un événement de santé système"""
        health_event = HealthCheckEvent(
            source="bot_engine",
            component="health_monitor",
            status="healthy",
            cpu_usage=self._health_data.cpu_usage,
            memory_usage=self._health_data.memory_usage,
            disk_usage=self._health_data.disk_usage,
            api_latency=self._health_data.api_latency,
            active_positions=self._health_data.active_positions,
            daily_pnl=self._health_data.daily_pnl
        )

        await self._message_bus.publish(health_event)

    async def _check_critical_limits(self):
        """Vérifie les limites critiques et déclenche l'arrêt si nécessaire"""
        # Vérification mémoire
        if self._health_data.memory_usage_mb > self._config.MAX_RAM_USAGE_GB * 1024:
            await self._trigger_emergency_stop(
                f"Memory usage exceeded: {self._health_data.memory_usage_mb:.1f}MB > "
                f"{self._config.MAX_RAM_USAGE_GB * 1024}MB"
            )

        # Vérification CPU
        if self._health_data.cpu_usage > self._config.MAX_CPU_USAGE_PERCENT:
            await self._trigger_emergency_stop(
                f"CPU usage exceeded: {self._health_data.cpu_usage:.1f}% > "
                f"{self._config.MAX_CPU_USAGE_PERCENT}%"
            )

    async def _check_system_health(self):
        """Vérification générale de santé du système"""
        current_time = datetime.utcnow()

        # Vérifie que le message bus fonctionne
        if not self._message_bus.is_running():
            await self._trigger_emergency_stop("Message bus stopped")

        # Vérifie la latence de traitement
        queue_size = self._message_bus.get_queue_size()
        if queue_size > 1000:  # Seuil arbitraire
            self._logger.warning(f"High message bus queue size: {queue_size}")

    async def _check_modules_health(self):
        """Vérifie la santé de tous les modules"""
        for module_name, module_info in self._modules.items():
            if module_info.status == "error" and module_info.error_count > 5:
                self._logger.error(f"Module {module_name} has too many errors, restarting...")
                await self._restart_module(module_name)

    async def _restart_module(self, module_name: str):
        """Redémarre un module défaillant"""
        try:
            self._logger.info(f"Restarting module: {module_name}")

            module_info = self._modules[module_name]

            # Arrête le module
            if hasattr(module_info.instance, 'stop'):
                await module_info.instance.stop()

            # Redémarre le module
            await self._start_module(module_name)

            self._logger.info(f"Module {module_name} restarted successfully")

        except Exception as e:
            self._logger.error(f"Failed to restart module {module_name}: {e}")

    async def _run_maintenance_tasks(self):
        """Exécute les tâches de maintenance périodiques"""
        current_time = datetime.utcnow()

        # Nettoyage des abonnements inactifs (toutes les heures)
        if not hasattr(self, '_last_cleanup') or (
            current_time - self._last_cleanup
        ).total_seconds() > 3600:
            self._message_bus.cleanup_inactive_subscriptions()
            self._last_cleanup = current_time

    async def _handle_emergency_stop(self, event):
        """Gère les événements d'arrêt d'urgence"""
        if self._emergency_stop_triggered:
            return

        self._emergency_stop_triggered = True
        self._state = BotState.EMERGENCY_STOP

        self._logger.critical(f"EMERGENCY STOP TRIGGERED: {event.trigger_reason}")

        # Arrête tous les modules critiques immédiatement
        await self._emergency_shutdown()

    async def _handle_system_error(self, event):
        """Gère les erreurs système"""
        self._stats["total_errors"] += 1
        self._logger.error(f"System error: {event.error_message}")

        # Si erreur critique, déclenche l'arrêt d'urgence
        if event.priority == Priority.CRITICAL:
            await self._trigger_emergency_stop(f"Critical system error: {event.error_message}")

    async def _trigger_emergency_stop(self, reason: str):
        """Déclenche un arrêt d'urgence"""
        emergency_event = EmergencyStopEvent(
            source="bot_engine",
            trigger_reason=reason,
            severity=Priority.CRITICAL,
            message=f"Emergency stop triggered: {reason}",
            action_required=True
        )

        await self._message_bus.publish(emergency_event)

    async def shutdown(self, emergency: bool = False):
        """Arrêt du bot"""
        if self._state in [BotState.STOPPING, BotState.STOPPED]:
            return

        shutdown_type = "EMERGENCY" if emergency else "GRACEFUL"
        self._logger.info(f"🛑 {shutdown_type} SHUTDOWN initiated...")

        self._state = BotState.STOPPING

        try:
            if emergency:
                await self._emergency_shutdown()
            else:
                await self._graceful_shutdown()

            self._state = BotState.STOPPED
            self._logger.info("✅ Bot shutdown completed")

        except Exception as e:
            self._logger.error(f"Error during shutdown: {e}")
            self._state = BotState.ERROR

    async def _graceful_shutdown(self):
        """Arrêt graceful du bot"""
        # 1. Arrête d'accepter de nouveaux ordres/signaux
        self._shutdown_event.set()

        # 2. Attend que les tâches en cours se terminent
        if self._main_loop_task and not self._main_loop_task.done():
            self._main_loop_task.cancel()

        if self._health_check_task and not self._health_check_task.done():
            self._health_check_task.cancel()

        # 3. Arrête les modules dans l'ordre inverse
        await self._stop_all_modules()

        # 4. Attend que la queue soit vide
        await self._message_bus.wait_for_empty_queue(timeout=30.0)

        # 5. Publie l'événement d'arrêt
        stop_event = SystemStopEvent(
            source="bot_engine",
            component="main",
            status="stopped",
            details={
                "shutdown_time": datetime.utcnow().isoformat(),
                "uptime_seconds": self._health_data.uptime_seconds,
                "total_events": self._stats["total_events_processed"],
                "total_errors": self._stats["total_errors"]
            }
        )
        await self._message_bus.publish(stop_event)

        # 6. Arrête le message bus
        await self._message_bus.stop()

    async def _emergency_shutdown(self):
        """Arrêt d'urgence immédiat"""
        self._logger.warning("Performing emergency shutdown...")

        # Annule toutes les tâches immédiatement
        if self._main_loop_task:
            self._main_loop_task.cancel()
        if self._health_check_task:
            self._health_check_task.cancel()

        # Arrête les modules critiques
        await self._stop_all_modules(emergency=True)

        # Arrête le message bus sans attendre
        await self._message_bus.stop()

    async def _stop_all_modules(self, emergency: bool = False):
        """Arrête tous les modules"""
        # Ordre inverse pour l'arrêt
        reverse_order = list(reversed(self._module_load_order))

        for module_name in reverse_order:
            if module_name in self._modules:
                try:
                    module_info = self._modules[module_name]

                    if hasattr(module_info.instance, 'stop'):
                        if emergency:
                            # Arrêt immédiat avec timeout court
                            await asyncio.wait_for(
                                module_info.instance.stop(),
                                timeout=5.0
                            )
                        else:
                            # Arrêt graceful
                            await module_info.instance.stop()

                    module_info.status = "stopped"
                    self._logger.info(f"Module {module_name} stopped")

                except Exception as e:
                    self._logger.error(f"Error stopping module {module_name}: {e}")

    async def _handle_startup_error(self, error: Exception):
        """Gère les erreurs de démarrage"""
        error_event = SystemErrorEvent(
            source="bot_engine",
            component="startup",
            error_type=type(error).__name__,
            error_message=str(error),
            priority=Priority.CRITICAL
        )

        if self._message_bus.is_running():
            await self._message_bus.publish(error_event)

        # Nettoyage en cas d'échec de démarrage
        await self._stop_all_modules(emergency=True)

        if self._message_bus.is_running():
            await self._message_bus.stop()

    # === FACTORY METHODS POUR LES MODULES ===

    async def _create_config_loader(self):
        """Crée le module de chargement de configuration"""
        from core.config_loader import ConfigLoader
        return ConfigLoader()

    async def _create_data_collector(self):
        """Crée le module de collecte de données"""
        from data_collection.realtime_data_collector import RealtimeDataCollector
        return RealtimeDataCollector()

    async def _create_strategy_manager(self):
        """Crée le gestionnaire de stratégies"""
        from core.strategy_manager import StrategyManager
        return StrategyManager()

    async def _create_risk_manager(self):
        """Crée le gestionnaire de risques"""
        from risk_management.risk_manager import RiskManager
        return RiskManager()

    async def _create_order_executor(self):
        """Crée l'exécuteur d'ordres"""
        from order_execution.order_executor import OrderExecutor
        return OrderExecutor()

    async def _create_dashboard(self):
        """Crée le tableau de bord"""
        if QApplication.instance() is None:
            QApplication(sys.argv)

        from dashboard.main_window import MainWindow
        return MainWindow(self._message_bus)

    # === MÉTHODES D'ACCÈS ===

    def get_state(self) -> BotState:
        """Retourne l'état actuel du bot"""
        return self._state

    def get_uptime(self) -> timedelta:
        """Retourne le temps de fonctionnement"""
        if self._start_time:
            return datetime.utcnow() - self._start_time
        return timedelta(0)

    def get_health_data(self) -> SystemHealth:
        """Retourne les données de santé"""
        return self._health_data

    def get_module_status(self) -> Dict[str, str]:
        """Retourne le statut de tous les modules"""
        return {name: info.status for name, info in self._modules.items()}

    def get_stats(self) -> Dict[str, Any]:
        """Retourne les statistiques du bot"""
        stats = self._stats.copy()
        stats.update({
            "state": self._state.value,
            "uptime_seconds": self.get_uptime().total_seconds(),
            "modules_count": len(self._modules),
            "message_bus_stats": self._message_bus.get_stats(),
            "health_data": self._health_data
        })
        return stats

    def is_running(self) -> bool:
        """Vérifie si le bot est en cours d'exécution"""
        return self._state == BotState.RUNNING


# Instance globale du moteur
bot_engine = BotEngine()
