from PyQt6.QtWidgets import QMainWindow, QWidget, QVBoxLayout, QHBoxLayout, QDockWidget, QTabWidget, QPushButton, QLabel, QTableWidget, QTableWidgetItem, QHeaderView
from PyQt6.QtCore import Qt, QTimer, QMetaObject
from PyQt6.QtGui import QColor
import pyqtgraph as pg
from decimal import Decimal
from typing import Dict, Any
import asyncio

from dashboard.log_widget import LogWidget
from dashboard.trading_chart_widget import TradingChartWidget
from dashboard.positions_widget import PositionsWidget
from dashboard.performance_dashboard import PerformanceDashboard
from dashboard.strategy_config_widget import StrategyConfigWidget

# Import de ton architecture
from core.message_bus import message_bus
from core.event_types import (
    EventType, BuySignalEvent, SellSignalEvent, 
    MarketDataCandleEvent, MarketDataTickEvent,
    OrderFilledEvent, PositionOpenedEvent, PositionClosedEvent,
    SystemStartEvent, SystemStopEvent, SystemErrorEvent
)
from utils.logger import get_logger


class MainWindow(QMainWindow):
    """Fenêtre principale du dashboard adaptée pour ton bot"""
    
    def __init__(self, message_bus_instance):
        super().__init__()
        self.message_bus = message_bus_instance
        self.logger = get_logger(__name__)
        
        # État du bot
        self.bot_running = False
        
        # Données en temps réel
        self.current_prices = {}
        self.active_positions = {}
        self.recent_trades = []
        
        # Configuration de l'interface
        self._setup_ui()
        self._setup_event_subscriptions()
        self._setup_timers()
        
        self.logger.info("Dashboard main window initialized")

    def _setup_ui(self):
        """Initialise l'interface utilisateur"""
        self.setWindowTitle("Bot de Trading Crypto - Dashboard")
        self.setMinimumSize(1400, 900)

        # Widget central - Graphique de trading
        self.trading_chart = TradingChartWidget(self.message_bus)
        self.setCentralWidget(self.trading_chart)

        # Dock des positions (droite)
        positions_dock = QDockWidget("Positions Ouvertes", self)
        self.positions_widget = PositionsWidget(self.message_bus)
        positions_dock.setWidget(self.positions_widget)
        self.addDockWidget(Qt.DockWidgetArea.RightDockWidgetArea, positions_dock)

        # Dock des performances (droite, sous positions)
        perf_dock = QDockWidget("Performances", self)
        self.perf_dashboard = PerformanceDashboard(self.message_bus)
        perf_dock.setWidget(self.perf_dashboard)
        self.addDockWidget(Qt.DockWidgetArea.RightDockWidgetArea, perf_dock)

        # Dock des logs (bas)
        log_dock = QDockWidget("Logs Système", self)
        self.log_widget = LogWidget(self.message_bus)
        log_dock.setWidget(self.log_widget)
        self.addDockWidget(Qt.DockWidgetArea.BottomDockWidgetArea, log_dock)

        # Dock configuration stratégies (gauche)
        strategy_dock = QDockWidget("Configuration Stratégies", self)
        self.strategy_config = StrategyConfigWidget(self.message_bus)
        strategy_dock.setWidget(self.strategy_config)
        self.addDockWidget(Qt.DockWidgetArea.LeftDockWidgetArea, strategy_dock)

        # Barre d'état
        self.statusBar().showMessage("Bot prêt - En attente de démarrage")

        # Barre d'outils avec contrôles principaux
        self._setup_toolbar()

    def _setup_toolbar(self):
        """Configure la barre d'outils"""
        toolbar = self.addToolBar("Contrôles")
        
        # Bouton démarrer/arrêter
        self.start_stop_button = QPushButton("▶ Démarrer Bot")
        self.start_stop_button.clicked.connect(self._toggle_bot)
        self.start_stop_button.setStyleSheet("""
            QPushButton {
                background-color: #4CAF50;
                color: white;
                border: none;
                padding: 8px 16px;
                font-weight: bold;
                border-radius: 4px;
            }
            QPushButton:hover {
                background-color: #45a049;
            }
        """)
        toolbar.addWidget(self.start_stop_button)
        
        toolbar.addSeparator()
        
        # Indicateur statut
        self.status_label = QLabel("🔴 Arrêté")
        self.status_label.setStyleSheet("color: red; font-weight: bold;")
        toolbar.addWidget(self.status_label)
        
        toolbar.addSeparator()
        
        # Mode paper trading
        self.paper_mode_button = QPushButton("📄 Mode Paper")
        self.paper_mode_button.setCheckable(True)
        self.paper_mode_button.setChecked(True)
        toolbar.addWidget(self.paper_mode_button)

    def _setup_event_subscriptions(self):
        """Configure les abonnements aux événements"""
        # Événements système
        self.message_bus.subscribe(
            callback=self._handle_system_event,
            event_types=[EventType.SYSTEM_START, EventType.SYSTEM_STOP, EventType.SYSTEM_ERROR],
            priority_filter=None,
            subscriber_name="main_window"
        )
        
        # Données de marché
        self.message_bus.subscribe(
            callback=self._handle_market_data,
            event_types=[EventType.MARKET_DATA_CANDLE, EventType.MARKET_DATA_TICK],
            priority_filter=None,
            subscriber_name="main_window"
        )
        
        # Signaux de trading
        self.message_bus.subscribe(
            callback=self._handle_trading_signal,
            event_types=[EventType.SIGNAL_BUY, EventType.SIGNAL_SELL],
            priority_filter=None,
            subscriber_name="main_window"
        )
        
        # Ordres et positions
        self.message_bus.subscribe(
            callback=self._handle_order_position,
            event_types=[EventType.ORDER_FILLED, EventType.POSITION_OPENED, EventType.POSITION_CLOSED],
            priority_filter=None,
            subscriber_name="main_window"
        )

    def _setup_timers(self):
        """Configure les timers de mise à jour"""
        # Timer principal pour l'interface
        self.ui_timer = QTimer()
        self.ui_timer.timeout.connect(self._update_ui)
        self.ui_timer.start(1000)  # Mise à jour chaque seconde
        
        # Timer pour traitement des événements asyncio
        self.async_timer = QTimer()
        self.async_timer.timeout.connect(self._process_async_events)
        self.async_timer.start(50)  # 20 FPS

    def _process_async_events(self):
        """Traite les événements asyncio dans la boucle Qt"""
        try:
            loop = asyncio.get_event_loop()
            if loop and loop.is_running():
                # Force le traitement de quelques événements en attente
                ready_count = len(loop._ready)
                for _ in range(min(5, ready_count)):
                    if loop._ready:
                        handle = loop._ready.popleft()
                        if not handle.cancelled():
                            handle._run()
        except Exception as e:
            self.logger.error(f"Erreur traitement événements async: {e}")

    def _toggle_bot(self):
        """Démarre ou arrête le bot"""
        if self.bot_running:
            self._stop_bot()
        else:
            self._start_bot()

    def _start_bot(self):
        """Démarre le bot"""
        try:
            # Publie l'événement de démarrage
            start_event = SystemStartEvent(
                source="dashboard",
                component="main_window",
                status="starting",
                details={
                    "paper_mode": self.paper_mode_button.isChecked(),
                    "user_initiated": True
                }
            )
            asyncio.create_task(self.message_bus.publish(start_event))
            
            self.logger.info("Demande de démarrage du bot envoyée")
            
        except Exception as e:
            self.logger.error(f"Erreur démarrage bot: {e}")
            self.statusBar().showMessage(f"Erreur: {str(e)}", 5000)

    def _stop_bot(self):
        """Arrête le bot"""
        try:
            # Publie l'événement d'arrêt
            stop_event = SystemStopEvent(
                source="dashboard",
                component="main_window",
                status="stopping",
                details={"user_initiated": True}
            )
            asyncio.create_task(self.message_bus.publish(stop_event))
            
            self.logger.info("Demande d'arrêt du bot envoyée")
            
        except Exception as e:
            self.logger.error(f"Erreur arrêt bot: {e}")

    async def _handle_system_event(self, event):
        """Gère les événements système"""
        try:
            if isinstance(event, SystemStartEvent):
                self.bot_running = True
                self.start_stop_button.setText("⏹ Arrêter Bot")
                self.start_stop_button.setStyleSheet("""
                    QPushButton {
                        background-color: #f44336;
                        color: white;
                        border: none;
                        padding: 8px 16px;
                        font-weight: bold;
                        border-radius: 4px;
                    }
                    QPushButton:hover {
                        background-color: #da190b;
                    }
                """)
                self.status_label.setText("🟢 En marche")
                self.status_label.setStyleSheet("color: green; font-weight: bold;")
                self.statusBar().showMessage("Bot démarré avec succès")
                
            elif isinstance(event, SystemStopEvent):
                self.bot_running = False
                self.start_stop_button.setText("▶ Démarrer Bot")
                self.start_stop_button.setStyleSheet("""
                    QPushButton {
                        background-color: #4CAF50;
                        color: white;
                        border: none;
                        padding: 8px 16px;
                        font-weight: bold;
                        border-radius: 4px;
                    }
                    QPushButton:hover {
                        background-color: #45a049;
                    }
                """)
                self.status_label.setText("🔴 Arrêté")
                self.status_label.setStyleSheet("color: red; font-weight: bold;")
                self.statusBar().showMessage("Bot arrêté")
                
            elif isinstance(event, SystemErrorEvent):
                self.statusBar().showMessage(f"Erreur système: {event.error_message}", 10000)
                
        except Exception as e:
            self.logger.error(f"Erreur gestion événement système: {e}")

    async def _handle_market_data(self, event):
        """Gère les données de marché"""
        try:
            if isinstance(event, MarketDataCandleEvent):
                # Met à jour les prix actuels
                self.current_prices[event.symbol] = float(event.close_price)
                
                # Transmet au graphique
                price_data = {
                    "symbol": event.symbol,
                    "timestamp": int(event.close_time.timestamp() * 1000),
                    "open": float(event.open_price),
                    "high": float(event.high_price),
                    "low": float(event.low_price),
                    "close": float(event.close_price),
                    "volume": float(event.volume)
                }
                self.trading_chart.update_data(price_data)
                
            elif isinstance(event, MarketDataTickEvent):
                self.current_prices[event.symbol] = float(event.price)
                
        except Exception as e:
            self.logger.error(f"Erreur données marché: {e}")

    async def _handle_trading_signal(self, event):
        """Gère les signaux de trading"""
        try:
            signal_type = "ACHAT" if isinstance(event, BuySignalEvent) else "VENTE"
            message = f"Signal {signal_type}: {event.symbol} (conf: {event.confidence:.1%}) - {event.reason}"
            
            self.statusBar().showMessage(message, 5000)
            self.logger.info(f"Signal reçu: {message}")
            
            # Ajoute un marqueur sur le graphique
            self.trading_chart.add_signal_marker(
                event.symbol,
                signal_type,
                float(event.suggested_price) if event.suggested_price else self.current_prices.get(event.symbol, 0)
            )
            
        except Exception as e:
            self.logger.error(f"Erreur signal trading: {e}")

    async def _handle_order_position(self, event):
        """Gère les ordres et positions"""
        try:
            if isinstance(event, OrderFilledEvent):
                trade_data = {
                    "timestamp": event.timestamp,
                    "symbol": event.symbol,
                    "side": event.side,
                    "quantity": float(event.quantity),
                    "price": float(event.price),
                    "commission": float(event.commission)
                }
                self.recent_trades.append(trade_data)
                
                # Limite l'historique
                if len(self.recent_trades) > 1000:
                    self.recent_trades = self.recent_trades[-500:]
                    
                message = f"Ordre exécuté: {event.side.upper()} {event.quantity} {event.symbol} @ {event.price}"
                self.statusBar().showMessage(message, 3000)
                
            elif isinstance(event, PositionOpenedEvent):
                self.active_positions[event.position_id] = {
                    "symbol": event.symbol,
                    "side": event.side,
                    "quantity": float(event.quantity),
                    "entry_price": float(event.entry_price),
                    "current_price": float(event.current_price),
                    "unrealized_pnl": float(event.unrealized_pnl)
                }
                
            elif isinstance(event, PositionClosedEvent):
                if event.position_id in self.active_positions:
                    del self.active_positions[event.position_id]
                    
                pnl_text = f"{event.realized_pnl:+.2f} USDT"
                message = f"Position fermée: {event.symbol} - P&L: {pnl_text}"
                self.statusBar().showMessage(message, 5000)
                
        except Exception as e:
            self.logger.error(f"Erreur ordre/position: {e}")

    def _update_ui(self):
        """Met à jour l'interface périodiquement"""
        try:
            # Met à jour le titre avec le nombre de positions
            position_count = len(self.active_positions)
            if position_count > 0:
                self.setWindowTitle(f"Bot de Trading Crypto - Dashboard [{position_count} positions]")
            else:
                self.setWindowTitle("Bot de Trading Crypto - Dashboard")
                
        except Exception as e:
            self.logger.error(f"Erreur mise à jour UI: {e}")

    def get_current_data(self):
        """Retourne les données actuelles pour les autres widgets"""
        return {
            "prices": self.current_prices,
            "positions": self.active_positions,
            "trades": self.recent_trades,
            "bot_running": self.bot_running
        }

    def update_bot_status(self, status: str):
        """Met à jour le statut du bot (appelé de l'extérieur)"""
        if status == "running":
            self.bot_running = True
            self.status_label.setText("🟢 En marche")
            self.status_label.setStyleSheet("color: green; font-weight: bold;")
        else:
            self.bot_running = False
            self.status_label.setText("🔴 Arrêté")
            self.status_label.setStyleSheet("color: red; font-weight: bold;")

    def log_message(self, level: str, component: str, message: str):
        """Ajoute un message aux logs (appelé de l'extérieur)"""
        self.log_widget.add_log_entry({
            "timestamp": asyncio.get_event_loop().time(),
            "level": level,
            "component": component,
            "message": message
        })

    def closeEvent(self, event):
        """Gère la fermeture de l'application"""
        try:
            if self.bot_running:
                self._stop_bot()
            
            # Arrête les timers
            if hasattr(self, 'ui_timer'):
                self.ui_timer.stop()
            if hasattr(self, 'async_timer'):
                self.async_timer.stop()
                
            self.logger.info("Dashboard fermé")
            event.accept()
            
        except Exception as e:
            self.logger.error(f"Erreur fermeture dashboard: {e}")
            event.accept()

    # Méthodes pour la compatibilité avec l'ancien code
    async def start(self):
        """Démarre le module dashboard (appelé par bot_engine)"""
        self.show()
        self.logger.info("Dashboard module started")

    async def stop(self):
        """Arrête le module dashboard (appelé par bot_engine)"""
        if self.bot_running:
            self._stop_bot()
        self.close()
        self.logger.info("Dashboard module stopped")