from PyQt6.QtWidgets import (QWidget, QVBoxLayout, QHBoxLayout, QLabel,
                           QGridLayout, QFrame, QPushButton, QProgressBar)
from PyQt6.QtCore import Qt, QTimer, pyqtSignal
from PyQt6.QtGui import QPalette, QColor, QFont
import pyqtgraph as pg
import numpy as np
from decimal import Decimal
from datetime import datetime, timedelta
from collections import deque
from typing import Dict, Any, List

# Import de ton architecture
from core.event_types import (
    EventType, PositionOpenedEvent, PositionClosedEvent,
    OrderFilledEvent, HealthCheckEvent
)
from utils.logger import get_logger


class MetricWidget(QFrame):
    """Widget pour afficher une métrique individuelle"""
    
    def __init__(self, title: str, unit: str = "", format_str: str = "{:.2f}"):
        super().__init__()
        self.title = title
        self.unit = unit
        self.format_str = format_str
        self.current_value = 0.0
        self.previous_value = 0.0
        
        self.setFrameStyle(QFrame.Shape.Box | QFrame.Shadow.Raised)
        self.setMinimumHeight(80)
        
        layout = QVBoxLayout()
        
        # Titre
        self.title_label = QLabel(title)
        self.title_label.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.title_label.setStyleSheet("font-size: 12px; color: #666; font-weight: bold;")
        layout.addWidget(self.title_label)
        
        # Valeur principale
        self.value_label = QLabel("0")
        self.value_label.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.value_label.setStyleSheet("font-size: 20px; font-weight: bold; color: #333;")
        layout.addWidget(self.value_label)
        
        # Changement (optionnel)
        self.change_label = QLabel("")
        self.change_label.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.change_label.setStyleSheet("font-size: 10px;")
        layout.addWidget(self.change_label)
        
        self.setLayout(layout)

    def update_value(self, value: float, color: str = None, show_change: bool = True):
        """Met à jour la valeur affichée"""
        self.previous_value = self.current_value
        self.current_value = value
        
        # Formate la valeur
        if isinstance(value, (int, float, Decimal)):
            formatted_value = self.format_str.format(float(value))
            if self.unit:
                formatted_value += f" {self.unit}"
        else:
            formatted_value = str(value)
        
        self.value_label.setText(formatted_value)
        
        # Couleur personnalisée
        if color:
            self.value_label.setStyleSheet(f"font-size: 20px; font-weight: bold; color: {color};")
        
        # Affiche le changement
        if show_change and self.previous_value != 0:
            change = value - self.previous_value
            change_percent = (change / abs(self.previous_value)) * 100
            
            if abs(change) > 0.01:  # Seuil minimal pour afficher le changement
                if change > 0:
                    self.change_label.setText(f"↗ +{change:.2f} ({change_percent:+.1f}%)")
                    self.change_label.setStyleSheet("font-size: 10px; color: green;")
                else:
                    self.change_label.setText(f"↘ {change:.2f} ({change_percent:+.1f}%)")
                    self.change_label.setStyleSheet("font-size: 10px; color: red;")
            else:
                self.change_label.setText("─ Stable")
                self.change_label.setStyleSheet("font-size: 10px; color: gray;")


class PerformanceDashboard(QWidget):
    """Dashboard de performance adapté pour ton bot"""
    
    # Signaux Qt
    metrics_updated = pyqtSignal(dict)
    
    def __init__(self, message_bus):
        super().__init__()
        self.message_bus = message_bus
        self.logger = get_logger(__name__)
        
        # Données de performance
        self.metrics = {
            "total_pnl": Decimal("0"),
            "daily_pnl": Decimal("0"), 
            "total_trades": 0,
            "winning_trades": 0,
            "losing_trades": 0,
            "win_rate": 0.0,
            "avg_profit": Decimal("0"),
            "avg_loss": Decimal("0"),
            "max_drawdown": 0.0,
            "sharpe_ratio": 0.0,
            "total_volume": Decimal("0"),
            "total_fees": Decimal("0"),
            "active_positions": 0,
            "balance": Decimal("1000")  # Capital initial
        }
        
        # Historique pour les graphiques
        self.equity_history = deque(maxlen=1000)
        self.pnl_history = deque(maxlen=1000)
        self.trades_history = []
        
        # Dernière mise à jour
        self.last_update = datetime.now()
        self.daily_start_balance = self.metrics["balance"]
        
        self._init_ui()
        self._setup_subscriptions()
        self._setup_timers()
        
        # Initialise l'historique
        self._initialize_history()

    def _init_ui(self):
        """Initialise l'interface utilisateur"""
        layout = QVBoxLayout()

        # En-tête
        header_layout = self._create_header()
        layout.addLayout(header_layout)

        # Grille des métriques principales
        metrics_grid = self._create_metrics_grid()
        layout.addLayout(metrics_grid)

        # Graphiques
        charts_layout = self._create_charts()
        layout.addLayout(charts_layout)

        # Statistiques détaillées
        details_layout = self._create_details_section()
        layout.addLayout(details_layout)

        self.setLayout(layout)

    def _create_header(self):
        """Crée l'en-tête du dashboard"""
        header_layout = QHBoxLayout()
        
        # Titre
        title_label = QLabel("📊 Performance Dashboard")
        title_label.setStyleSheet("font-size: 18px; font-weight: bold; color: #2196F3;")
        header_layout.addWidget(title_label)
        
        header_layout.addStretch()
        
        # Dernière mise à jour
        self.last_update_label = QLabel(f"Dernière MAJ: {datetime.now().strftime('%H:%M:%S')}")
        self.last_update_label.setStyleSheet("font-size: 10px; color: #666;")
        header_layout.addWidget(self.last_update_label)
        
        # Bouton reset
        reset_btn = QPushButton("🔄 Reset")
        reset_btn.clicked.connect(self._reset_metrics)
        reset_btn.setMaximumWidth(80)
        header_layout.addWidget(reset_btn)
        
        return header_layout

    def _create_metrics_grid(self):
        """Crée la grille des métriques principales"""
        metrics_layout = QGridLayout()

        # Création des widgets de métriques
        self.metric_widgets = {}
        
        # Ligne 1
        self.metric_widgets["balance"] = MetricWidget("Balance", "USDT", "{:.2f}")
        self.metric_widgets["total_pnl"] = MetricWidget("P&L Total", "USDT", "{:+.8f}")
        self.metric_widgets["daily_pnl"] = MetricWidget("P&L Journalier", "USDT", "{:+.8f}")
        self.metric_widgets["win_rate"] = MetricWidget("Win Rate", "%", "{:.1f}")
        
        # Ligne 2  
        self.metric_widgets["total_trades"] = MetricWidget("Trades Total", "", "{:.0f}")
        self.metric_widgets["active_positions"] = MetricWidget("Positions Actives", "", "{:.0f}")
        self.metric_widgets["sharpe_ratio"] = MetricWidget("Sharpe Ratio", "", "{:.2f}")
        self.metric_widgets["max_drawdown"] = MetricWidget("Drawdown Max", "%", "{:.2f}")
        
        # Ligne 3
        self.metric_widgets["avg_profit"] = MetricWidget("Profit Moyen", "USDT", "{:.8f}")
        self.metric_widgets["avg_loss"] = MetricWidget("Perte Moyenne", "USDT", "{:.8f}")
        self.metric_widgets["total_volume"] = MetricWidget("Volume Total", "USDT", "{:.2f}")
        self.metric_widgets["total_fees"] = MetricWidget("Frais Total", "USDT", "{:.8f}")

        # Placement dans la grille (4 colonnes)
        positions = [
            (0, 0), (0, 1), (0, 2), (0, 3),  # Ligne 1
            (1, 0), (1, 1), (1, 2), (1, 3),  # Ligne 2
            (2, 0), (2, 1), (2, 2), (2, 3)   # Ligne 3
        ]
        
        for i, (name, widget) in enumerate(self.metric_widgets.items()):
            if i < len(positions):
                row, col = positions[i]
                metrics_layout.addWidget(widget, row, col)

        return metrics_layout

    def _create_charts(self):
        """Crée les graphiques"""
        charts_layout = QHBoxLayout()
        
        # Graphique de l'équité
        self.equity_plot = pg.PlotWidget(title="Courbe d'Équité")
        self.equity_plot.setBackground('w')
        self.equity_plot.showGrid(x=True, y=True, alpha=0.3)
        self.equity_plot.setLabel('left', 'Balance', units='USDT')
        self.equity_plot.setLabel('bottom', 'Temps')
        self.equity_curve = self.equity_plot.plot(pen=pg.mkPen(color='blue', width=2))
        charts_layout.addWidget(self.equity_plot)
        
        # Graphique P&L journalier
        self.pnl_plot = pg.PlotWidget(title="P&L Journalier")
        self.pnl_plot.setBackground('w')
        self.pnl_plot.showGrid(x=True, y=True, alpha=0.3)
        self.pnl_plot.setLabel('left', 'P&L', units='USDT')
        self.pnl_plot.setLabel('bottom', 'Temps')
        
        # Barres P&L (vert pour profit, rouge pour perte)
        self.pnl_bars = pg.BarGraphItem(x=[], height=[], width=0.8, brush='lightblue')
        self.pnl_plot.addItem(self.pnl_bars)
        charts_layout.addWidget(self.pnl_plot)
        
        return charts_layout

    def _create_details_section(self):
        """Crée la section des détails"""
        details_layout = QHBoxLayout()
        
        # Statistiques de trading
        trading_frame = QFrame()
        trading_frame.setFrameStyle(QFrame.Shape.Box)
        trading_layout = QVBoxLayout()
        
        trading_title = QLabel("📈 Statistiques de Trading")
        trading_title.setStyleSheet("font-weight: bold; font-size: 14px; color: #2196F3;")
        trading_layout.addWidget(trading_title)
        
        self.trading_stats_label = QLabel()
        self.trading_stats_label.setStyleSheet("font-size: 11px; color: #333;")
        trading_layout.addWidget(self.trading_stats_label)
        
        trading_frame.setLayout(trading_layout)
        details_layout.addWidget(trading_frame)
        
        # Métriques de risque
        risk_frame = QFrame()
        risk_frame.setFrameStyle(QFrame.Shape.Box)
        risk_layout = QVBoxLayout()
        
        risk_title = QLabel("⚠️ Métriques de Risque")
        risk_title.setStyleSheet("font-weight: bold; font-size: 14px; color: #FF9800;")
        risk_layout.addWidget(risk_title)
        
        self.risk_stats_label = QLabel()
        self.risk_stats_label.setStyleSheet("font-size: 11px; color: #333;")
        risk_layout.addWidget(self.risk_stats_label)
        
        risk_frame.setLayout(risk_layout)
        details_layout.addWidget(risk_frame)
        
        # Barre de progression du drawdown
        drawdown_frame = QFrame()
        drawdown_frame.setFrameStyle(QFrame.Shape.Box)
        drawdown_layout = QVBoxLayout()
        
        drawdown_title = QLabel("📉 Drawdown Actuel")
        drawdown_title.setStyleSheet("font-weight: bold; font-size: 14px; color: #f44336;")
        drawdown_layout.addWidget(drawdown_title)
        
        self.drawdown_bar = QProgressBar()
        self.drawdown_bar.setRange(0, 100)
        self.drawdown_bar.setValue(0)
        self.drawdown_bar.setStyleSheet("""
            QProgressBar {
                border: 2px solid grey;
                border-radius: 5px;
                text-align: center;
            }
            QProgressBar::chunk {
                background-color: #f44336;
                border-radius: 3px;
            }
        """)
        drawdown_layout.addWidget(self.drawdown_bar)
        
        self.drawdown_label = QLabel("0.00% / 10.00% Max")
        self.drawdown_label.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.drawdown_label.setStyleSheet("font-size: 10px; color: #666;")
        drawdown_layout.addWidget(self.drawdown_label)
        
        drawdown_frame.setLayout(drawdown_layout)
        details_layout.addWidget(drawdown_frame)
        
        return details_layout

    def _setup_subscriptions(self):
        """Configure les abonnements aux événements"""
        # Événements de trading
        self.message_bus.subscribe(
            self._handle_trading_events,
            [EventType.ORDER_FILLED, EventType.POSITION_OPENED, 
             EventType.POSITION_CLOSED],
            subscriber_name="performance_dashboard"
        )
        
        # Événements de santé système
        self.message_bus.subscribe(
            self._handle_health_events,
            [EventType.SYSTEM_HEALTH_CHECK],
            subscriber_name="performance_dashboard"
        )

    def _setup_timers(self):
        """Configure les timers"""
        # Timer principal pour mise à jour
        self.update_timer = QTimer()
        self.update_timer.timeout.connect(self._update_display)
        self.update_timer.start(2000)  # Mise à jour toutes les 2 secondes
        
        # Timer pour nouvelle journée
        self.daily_timer = QTimer()
        self.daily_timer.timeout.connect(self._check_new_day)
        self.daily_timer.start(60000)  # Vérifie chaque minute

    def _initialize_history(self):
        """Initialise l'historique"""
        now = datetime.now()
        self.equity_history.append((now, float(self.metrics["balance"])))
        self.pnl_history.append((now, 0.0))

    async def _handle_trading_events(self, event):
        """Gère les événements de trading"""
        try:
            if isinstance(event, OrderFilledEvent):
                self._process_order_filled(event)
                
            elif isinstance(event, PositionOpenedEvent):
                self._process_position_opened(event)
                
            elif isinstance(event, PositionClosedEvent):
                self._process_position_closed(event)
                
        except Exception as e:
            self.logger.error(f"Erreur événement trading: {e}")

    async def _handle_health_events(self, event):
        """Gère les événements de santé système"""
        try:
            if isinstance(event, HealthCheckEvent):
                # Met à jour le nombre de positions actives
                self.metrics["active_positions"] = event.active_positions
                
        except Exception as e:
            self.logger.error(f"Erreur événement santé: {e}")

    def _process_order_filled(self, event: OrderFilledEvent):
        """Traite un ordre exécuté"""
        # Met à jour les frais
        self.metrics["total_fees"] += event.commission
        
        # Met à jour le volume
        volume = event.quantity * event.price
        self.metrics["total_volume"] += volume

    def _process_position_opened(self, event: PositionOpenedEvent):
        """Traite une position ouverte"""
        self.metrics["active_positions"] += 1

    def _process_position_closed(self, event: PositionClosedEvent):
        """Traite une position fermée"""
        self.metrics["active_positions"] = max(0, self.metrics["active_positions"] - 1)
        
        # Met à jour les statistiques de trading
        pnl = event.realized_pnl
        self.metrics["total_pnl"] += pnl
        self.metrics["daily_pnl"] += pnl
        self.metrics["balance"] += pnl
        self.metrics["total_trades"] += 1
        
        # Enregistre le trade
        trade_record = {
            "timestamp": event.timestamp,
            "symbol": event.symbol,
            "pnl": float(pnl),
            "duration": (event.timestamp - event.timestamp).total_seconds()  # Approximation
        }
        self.trades_history.append(trade_record)
        
        # Met à jour win/loss
        if pnl > 0:
            self.metrics["winning_trades"] += 1
        else:
            self.metrics["losing_trades"] += 1
        
        # Recalcule les moyennes
        self._recalculate_averages()
        
        # Met à jour l'historique
        now = datetime.now()
        self.equity_history.append((now, float(self.metrics["balance"])))
        self.pnl_history.append((now, float(pnl)))
        
        # Calcule le drawdown
        self._calculate_drawdown()

    def _recalculate_averages(self):
        """Recalcule les moyennes profit/perte"""
        if self.metrics["winning_trades"] > 0:
            profits = [t["pnl"] for t in self.trades_history if t["pnl"] > 0]
            self.metrics["avg_profit"] = Decimal(str(sum(profits) / len(profits)))
        
        if self.metrics["losing_trades"] > 0:
            losses = [t["pnl"] for t in self.trades_history if t["pnl"] < 0]
            self.metrics["avg_loss"] = Decimal(str(sum(losses) / len(losses)))
        
        # Win rate
        total_trades = self.metrics["total_trades"]
        if total_trades > 0:
            self.metrics["win_rate"] = (self.metrics["winning_trades"] / total_trades) * 100
        
        # Sharpe ratio (approximation simple)
        if len(self.trades_history) > 10:
            returns = [t["pnl"] for t in self.trades_history[-30:]]  # 30 derniers trades
            if returns:
                avg_return = sum(returns) / len(returns)
                volatility = np.std(returns) if len(returns) > 1 else 1
                self.metrics["sharpe_ratio"] = avg_return / volatility if volatility > 0 else 0

    def _calculate_drawdown(self):
        """Calcule le drawdown maximum"""
        if len(self.equity_history) < 2:
            return
            
        equity_values = [e[1] for e in self.equity_history]
        peak = equity_values[0]
        max_drawdown = 0
        
        for value in equity_values:
            if value > peak:
                peak = value
            drawdown = (peak - value) / peak * 100
            max_drawdown = max(max_drawdown, drawdown)
        
        self.metrics["max_drawdown"] = max_drawdown

    def _update_display(self):
        """Met à jour l'affichage"""
        try:
            # Met à jour les widgets de métriques
            self._update_metric_widgets()
            
            # Met à jour les graphiques
            self._update_charts()
            
            # Met à jour les statistiques détaillées
            self._update_detailed_stats()
            
            # Met à jour l'en-tête
            self.last_update_label.setText(f"Dernière MAJ: {datetime.now().strftime('%H:%M:%S')}")
            
            # Émet le signal de mise à jour
            self.metrics_updated.emit(dict(self.metrics))
            
        except Exception as e:
            self.logger.error(f"Erreur mise à jour affichage: {e}")

    def _update_metric_widgets(self):
        """Met à jour les widgets de métriques"""
        for name, widget in self.metric_widgets.items():
            value = self.metrics.get(name, 0)
            
            # Couleurs spéciales selon la métrique
            color = None
            if name in ["total_pnl", "daily_pnl"]:
                color = "green" if float(value) > 0 else "red" if float(value) < 0 else "black"
            elif name == "win_rate":
                color = "green" if value > 50 else "orange" if value > 30 else "red"
            elif name == "sharpe_ratio":
                color = "green" if value > 1 else "orange" if value > 0 else "red"
            elif name == "max_drawdown":
                color = "red" if value > 10 else "orange" if value > 5 else "green"
            
            widget.update_value(float(value), color)

    def _update_charts(self):
        """Met à jour les graphiques"""
        try:
            # Graphique d'équité
            if len(self.equity_history) > 1:
                times = [i for i in range(len(self.equity_history))]
                values = [e[1] for e in self.equity_history]
                self.equity_curve.setData(x=times, y=values)
            
            # Graphique P&L
            if len(self.pnl_history) > 1:
                times = list(range(len(self.pnl_history)))
                pnl_values = [p[1] for p in self.pnl_history]
                
                # Couleurs conditionnelles pour les barres
                colors = ['green' if pnl >= 0 else 'red' for pnl in pnl_values]
                self.pnl_bars.setOpts(x=times, height=pnl_values, brushes=colors)
            
        except Exception as e:
            self.logger.error(f"Erreur mise à jour graphiques: {e}")

    def _update_detailed_stats(self):
        """Met à jour les statistiques détaillées"""
        try:
            # Statistiques de trading
            trading_stats = f"""
Trades gagnants: {self.metrics['winning_trades']}
Trades perdants: {self.metrics['losing_trades']}
Ratio Profit/Perte: {abs(float(self.metrics['avg_profit']) / float(self.metrics['avg_loss'])) if self.metrics['avg_loss'] != 0 else 0:.2f}
Volume moyen par trade: {float(self.metrics['total_volume']) / max(1, self.metrics['total_trades']):.2f} USDT
Frais moyens par trade: {float(self.metrics['total_fees']) / max(1, self.metrics['total_trades']):.8f} USDT
            """.strip()
            self.trading_stats_label.setText(trading_stats)
            
            # Métriques de risque
            current_drawdown = self._get_current_drawdown()
            risk_stats = f"""
Drawdown actuel: {current_drawdown:.2f}%
Exposition max recommandée: 25%
Nombre max de positions: 10
Risk-Reward ratio: {abs(float(self.metrics['avg_profit']) / float(self.metrics['avg_loss'])) if self.metrics['avg_loss'] != 0 else 0:.2f}
Volatilité (30j): {self._calculate_volatility():.2f}%
            """.strip()
            self.risk_stats_label.setText(risk_stats)
            
            # Barre de drawdown
            max_allowed_drawdown = 10.0  # 10% max
            drawdown_percent = min(100, (current_drawdown / max_allowed_drawdown) * 100)
            self.drawdown_bar.setValue(int(drawdown_percent))
            self.drawdown_label.setText(f"{current_drawdown:.2f}% / {max_allowed_drawdown}% Max")
            
        except Exception as e:
            self.logger.error(f"Erreur mise à jour stats détaillées: {e}")

    def _get_current_drawdown(self) -> float:
        """Calcule le drawdown actuel"""
        if len(self.equity_history) < 2:
            return 0.0
            
        equity_values = [e[1] for e in self.equity_history]
        peak = max(equity_values)
        current = equity_values[-1]
        
        return (peak - current) / peak * 100 if peak > 0 else 0.0

    def _calculate_volatility(self) -> float:
        """Calcule la volatilité des 30 derniers jours"""
        if len(self.trades_history) < 10:
            return 0.0
            
        recent_pnls = [t["pnl"] for t in self.trades_history[-30:]]
        return float(np.std(recent_pnls)) if recent_pnls else 0.0

    def _check_new_day(self):
        """Vérifie si on a changé de jour"""
        now = datetime.now()
        if now.date() > self.last_update.date():
            # Nouveau jour - reset du P&L journalier
            self.metrics["daily_pnl"] = Decimal("0")
            self.daily_start_balance = self.metrics["balance"]
            self.last_update = now
            self.logger.info("Nouveau jour - Reset P&L journalier")

    def _reset_metrics(self):
        """Remet à zéro toutes les métriques"""
        try:
            self.metrics = {
                "total_pnl": Decimal("0"),
                "daily_pnl": Decimal("0"),
                "total_trades": 0,
                "winning_trades": 0,
                "losing_trades": 0,
                "win_rate": 0.0,
                "avg_profit": Decimal("0"),
                "avg_loss": Decimal("0"),
                "max_drawdown": 0.0,
                "sharpe_ratio": 0.0,
                "total_volume": Decimal("0"),
                "total_fees": Decimal("0"),
                "active_positions": 0,
                "balance": Decimal("1000")
            }
            
            # Clear historiques
            self.equity_history.clear()
            self.pnl_history.clear()
            self.trades_history.clear()
            
            # Réinitialise
            self._initialize_history()
            self.daily_start_balance = self.metrics["balance"]
            
            # Clear graphiques
            self.equity_curve.setData([], [])
            self.pnl_bars.setOpts(x=[], height=[])
            
            self.logger.info("Métriques de performance réinitialisées")
            
        except Exception as e:
            self.logger.error(f"Erreur reset métriques: {e}")

    # Méthodes publiques pour compatibilité
    def update_metrics(self, metrics: Dict[str, Any]):
        """Met à jour les métriques (pour compatibilité)"""
        try:
            for key, value in metrics.items():
                if key in self.metrics:
                    if isinstance(value, (int, float)):
                        if key in ["total_pnl", "daily_pnl", "avg_profit", "avg_loss", "balance", "total_volume", "total_fees"]:
                            self.metrics[key] = Decimal(str(value))
                        else:
                            self.metrics[key] = value
                    else:
                        self.metrics[key] = value
                        
        except Exception as e:
            self.logger.error(f"Erreur mise à jour métriques externes: {e}")

    def get_current_metrics(self) -> Dict[str, Any]:
        """Retourne les métriques actuelles"""
        return dict(self.metrics)

    def add_trade_result(self, pnl: float, symbol: str = ""):
        """Ajoute manuellement un résultat de trade"""
        now = datetime.now()
        trade_record = {
            "timestamp": now,
            "symbol": symbol,
            "pnl": pnl,
            "duration": 0
        }
        
        self.trades_history.append(trade_record)
        self.metrics["total_pnl"] += Decimal(str(pnl))
        self.metrics["daily_pnl"] += Decimal(str(pnl))
        self.metrics["balance"] += Decimal(str(pnl))
        self.metrics["total_trades"] += 1
        
        if pnl > 0:
            self.metrics["winning_trades"] += 1
        else:
            self.metrics["losing_trades"] += 1
            
        self._recalculate_averages()
        self.equity_history.append((now, float(self.metrics["balance"])))
        self.pnl_history.append((now, pnl))