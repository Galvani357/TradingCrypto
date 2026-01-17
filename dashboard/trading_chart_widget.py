from PyQt6.QtWidgets import (QWidget, QVBoxLayout, QHBoxLayout, QComboBox, 
                           QLabel, QPushButton, QCheckBox, QSpinBox)
from PyQt6.QtCore import Qt, QTimer, pyqtSignal
from PyQt6.QtGui import QColor
import pyqtgraph as pg
import numpy as np
from collections import deque, defaultdict
from datetime import datetime, timedelta
from decimal import Decimal
from typing import Dict, List, Tuple, Optional

# Import de ton architecture
from core.event_types import (
    EventType, MarketDataCandleEvent, MarketDataTickEvent,
    BuySignalEvent, SellSignalEvent, OrderFilledEvent
)
from config.settings import GENERAL_CONFIG
from utils.logger import get_logger


class TradingChartWidget(QWidget):
    """Widget graphique de trading adapté pour ton bot"""
    
    # Signaux Qt
    symbol_changed = pyqtSignal(str)
    timeframe_changed = pyqtSignal(str)
    
    def __init__(self, message_bus, max_points=2000):
        super().__init__()
        self.message_bus = message_bus
        self.max_points = max_points
        self.logger = get_logger(__name__)
        
        # Données des graphiques par symbole et timeframe
        self.chart_data: Dict[str, Dict[str, deque]] = defaultdict(lambda: {
            "timestamps": deque(maxlen=max_points),
            "open": deque(maxlen=max_points),
            "high": deque(maxlen=max_points),
            "low": deque(maxlen=max_points),
            "close": deque(maxlen=max_points),
            "volume": deque(maxlen=max_points)
        })
        
        # Marqueurs de trading
        self.trade_markers: Dict[str, List[Dict]] = defaultdict(list)
        self.signal_markers: Dict[str, List[Dict]] = defaultdict(list)
        
        # Configuration
        self.current_symbol = GENERAL_CONFIG.TARGET_PAIRS[0].replace("/", "") if GENERAL_CONFIG.TARGET_PAIRS else "BTCUSDT"
        self.current_timeframe = GENERAL_CONFIG.DEFAULT_TIMEFRAME
        
        # État de l'affichage
        self.auto_scale = True
        self.show_volume = True
        self.show_signals = True
        self.show_trades = True
        
        self._init_ui()
        self._setup_plots()
        self._setup_subscriptions()
        self._setup_timers()

    def _init_ui(self):
        """Initialise l'interface utilisateur"""
        layout = QVBoxLayout()

        # Contrôles en haut
        controls_layout = self._create_controls()
        layout.addLayout(controls_layout)

        # Widget graphique principal
        self.chart_widget = pg.GraphicsLayoutWidget()
        self.chart_widget.setBackground('w')  # Fond blanc
        layout.addWidget(self.chart_widget)

        self.setLayout(layout)

    def _create_controls(self):
        """Crée les contrôles du graphique"""
        controls_layout = QHBoxLayout()

        # Sélecteur de symbole
        controls_layout.addWidget(QLabel("Symbole:"))
        self.symbol_selector = QComboBox()
        # Charge les symboles depuis la config
        symbols = [pair.replace("/", "") for pair in GENERAL_CONFIG.TARGET_PAIRS]
        self.symbol_selector.addItems(symbols)
        if self.current_symbol in symbols:
            self.symbol_selector.setCurrentText(self.current_symbol)
        self.symbol_selector.currentTextChanged.connect(self._on_symbol_changed)
        controls_layout.addWidget(self.symbol_selector)

        # Sélecteur de timeframe
        controls_layout.addWidget(QLabel("Timeframe:"))
        self.timeframe_selector = QComboBox()
        self.timeframe_selector.addItems(GENERAL_CONFIG.TIMEFRAMES)
        self.timeframe_selector.setCurrentText(self.current_timeframe)
        self.timeframe_selector.currentTextChanged.connect(self._on_timeframe_changed)
        controls_layout.addWidget(self.timeframe_selector)

        controls_layout.addWidget(QLabel("|"))

        # Options d'affichage
        self.volume_checkbox = QCheckBox("Volume")
        self.volume_checkbox.setChecked(self.show_volume)
        self.volume_checkbox.toggled.connect(self._toggle_volume)
        controls_layout.addWidget(self.volume_checkbox)

        self.signals_checkbox = QCheckBox("Signaux")
        self.signals_checkbox.setChecked(self.show_signals)
        self.signals_checkbox.toggled.connect(self._toggle_signals)
        controls_layout.addWidget(self.signals_checkbox)

        self.trades_checkbox = QCheckBox("Trades")
        self.trades_checkbox.setChecked(self.show_trades)
        self.trades_checkbox.toggled.connect(self._toggle_trades)
        controls_layout.addWidget(self.trades_checkbox)

        controls_layout.addWidget(QLabel("|"))

        # Nombre de points à afficher
        controls_layout.addWidget(QLabel("Points:"))
        self.points_spinbox = QSpinBox()
        self.points_spinbox.setRange(100, 5000)
        self.points_spinbox.setValue(self.max_points)
        self.points_spinbox.valueChanged.connect(self._on_points_changed)
        controls_layout.addWidget(self.points_spinbox)

        # Auto-scale
        self.autoscale_checkbox = QCheckBox("Auto-scale")
        self.autoscale_checkbox.setChecked(self.auto_scale)
        self.autoscale_checkbox.toggled.connect(self._toggle_autoscale)
        controls_layout.addWidget(self.autoscale_checkbox)

        # Bouton reset
        reset_btn = QPushButton("🔄 Reset")
        reset_btn.clicked.connect(self._reset_chart)
        controls_layout.addWidget(reset_btn)

        controls_layout.addStretch()

        return controls_layout

    def _setup_plots(self):
        """Configure les graphiques"""
        # Graphique principal des prix (candlesticks)
        self.price_plot = self.chart_widget.addPlot(row=0, col=0, title="Prix")
        self.price_plot.showGrid(x=True, y=True, alpha=0.3)
        self.price_plot.setLabel('left', 'Prix', units='USDT')
        self.price_plot.setLabel('bottom', 'Temps')
        
        # Courbe des prix (ligne de fermeture)
        self.price_curve = self.price_plot.plot(pen=pg.mkPen(color='blue', width=2))
        
        # Courbes High/Low
        self.high_curve = self.price_plot.plot(pen=pg.mkPen(color='green', width=1, style=Qt.PenStyle.DotLine))
        self.low_curve = self.price_plot.plot(pen=pg.mkPen(color='red', width=1, style=Qt.PenStyle.DotLine))
        
        # Scatter plots pour les marqueurs
        self.buy_signals_scatter = pg.ScatterPlotItem(
            symbol='t1', size=15, brush=pg.mkBrush(color='green'), pen=pg.mkPen(color='darkgreen', width=2)
        )
        self.sell_signals_scatter = pg.ScatterPlotItem(
            symbol='t', size=15, brush=pg.mkBrush(color='red'), pen=pg.mkPen(color='darkred', width=2)
        )
        self.buy_trades_scatter = pg.ScatterPlotItem(
            symbol='o', size=12, brush=pg.mkBrush(color='lime'), pen=pg.mkPen(color='green', width=2)
        )
        self.sell_trades_scatter = pg.ScatterPlotItem(
            symbol='o', size=12, brush=pg.mkBrush(color='orange'), pen=pg.mkPen(color='red', width=2)
        )
        
        # Ajoute les scatter plots
        self.price_plot.addItem(self.buy_signals_scatter)
        self.price_plot.addItem(self.sell_signals_scatter)
        self.price_plot.addItem(self.buy_trades_scatter)
        self.price_plot.addItem(self.sell_trades_scatter)

        # Graphique des volumes (en bas)
        self.volume_plot = self.chart_widget.addPlot(row=1, col=0, title="Volume")
        self.volume_plot.showGrid(x=True, y=True, alpha=0.3)
        self.volume_plot.setLabel('left', 'Volume')
        self.volume_plot.setMaximumHeight(150)  # Limite la hauteur
        
        # Barres de volume
        self.volume_bars = pg.BarGraphItem(x=[], height=[], width=0.8, brush='lightblue')
        self.volume_plot.addItem(self.volume_bars)

        # Liaison des axes X
        self.volume_plot.setXLink(self.price_plot)
        
        # Configuration initiale de la visibilité
        self.volume_plot.setVisible(self.show_volume)

    def _setup_subscriptions(self):
        """Configure les abonnements aux événements"""
        # Données de marché
        self.message_bus.subscribe(
            self._handle_market_data,
            [EventType.MARKET_DATA_CANDLE, EventType.MARKET_DATA_TICK],
            subscriber_name="trading_chart"
        )
        
        # Signaux de trading
        self.message_bus.subscribe(
            self._handle_trading_signals,
            [EventType.SIGNAL_BUY, EventType.SIGNAL_SELL],
            subscriber_name="trading_chart"
        )
        
        # Trades exécutés
        self.message_bus.subscribe(
            self._handle_trades,
            [EventType.ORDER_FILLED],
            subscriber_name="trading_chart"
        )

    def _setup_timers(self):
        """Configure les timers"""
        # Timer pour mise à jour du graphique
        self.update_timer = QTimer()
        self.update_timer.timeout.connect(self._update_chart)
        self.update_timer.start(1000)  # Mise à jour chaque seconde

    async def _handle_market_data(self, event):
        """Gère les données de marché"""
        try:
            if isinstance(event, MarketDataCandleEvent):
                if event.symbol == self.current_symbol and event.timeframe == self.current_timeframe:
                    self._add_candle_data(event)
                    
            elif isinstance(event, MarketDataTickEvent):
                if event.symbol == self.current_symbol:
                    self._update_current_price(event)
                    
        except Exception as e:
            self.logger.error(f"Erreur données marché: {e}")

    async def _handle_trading_signals(self, event):
        """Gère les signaux de trading"""
        try:
            if event.symbol == self.current_symbol:
                signal_data = {
                    "timestamp": event.timestamp,
                    "price": float(event.suggested_price) if event.suggested_price else 0,
                    "type": "BUY" if isinstance(event, BuySignalEvent) else "SELL",
                    "confidence": event.confidence,
                    "strategy": event.strategy_name,
                    "reason": event.reason
                }
                
                self.signal_markers[self.current_symbol].append(signal_data)
                
                # Limite le nombre de marqueurs
                if len(self.signal_markers[self.current_symbol]) > 1000:
                    self.signal_markers[self.current_symbol] = self.signal_markers[self.current_symbol][-500:]
                    
        except Exception as e:
            self.logger.error(f"Erreur signal trading: {e}")

    async def _handle_trades(self, event):
        """Gère les trades exécutés"""
        try:
            if event.symbol == self.current_symbol:
                trade_data = {
                    "timestamp": event.timestamp,
                    "price": float(event.price),
                    "quantity": float(event.quantity),
                    "side": event.side,
                    "commission": float(event.commission)
                }
                
                self.trade_markers[self.current_symbol].append(trade_data)
                
                # Limite le nombre de marqueurs
                if len(self.trade_markers[self.current_symbol]) > 1000:
                    self.trade_markers[self.current_symbol] = self.trade_markers[self.current_symbol][-500:]
                    
        except Exception as e:
            self.logger.error(f"Erreur trade: {e}")

    def _add_candle_data(self, event: MarketDataCandleEvent):
        """Ajoute des données de bougie"""
        try:
            symbol_data = self.chart_data[self.current_symbol]
            
            # Convertit le timestamp en index
            timestamp_ms = int(event.close_time.timestamp() * 1000)
            
            symbol_data["timestamps"].append(timestamp_ms)
            symbol_data["open"].append(float(event.open_price))
            symbol_data["high"].append(float(event.high_price))
            symbol_data["low"].append(float(event.low_price))
            symbol_data["close"].append(float(event.close_price))
            symbol_data["volume"].append(float(event.volume))
            
        except Exception as e:
            self.logger.error(f"Erreur ajout données bougie: {e}")

    def _update_current_price(self, event: MarketDataTickEvent):
        """Met à jour le prix actuel"""
        try:
            # Met à jour le dernier prix de fermeture si on a des données
            symbol_data = self.chart_data[self.current_symbol]
            if symbol_data["close"]:
                symbol_data["close"][-1] = float(event.price)
                
        except Exception as e:
            self.logger.error(f"Erreur mise à jour prix: {e}")

    def _update_chart(self):
        """Met à jour l'affichage du graphique"""
        try:
            symbol_data = self.chart_data[self.current_symbol]
            
            if not symbol_data["close"]:
                return  # Pas de données à afficher
                
            # Prépare les données pour l'affichage
            x_data = list(range(len(symbol_data["close"])))
            
            # Met à jour la courbe des prix
            self.price_curve.setData(x=x_data, y=list(symbol_data["close"]))
            
            # Met à jour les courbes high/low si demandé
            if len(symbol_data["high"]) == len(x_data):
                self.high_curve.setData(x=x_data, y=list(symbol_data["high"]))
                self.low_curve.setData(x=x_data, y=list(symbol_data["low"]))
            
            # Met à jour le volume si visible
            if self.show_volume and symbol_data["volume"]:
                self.volume_bars.setOpts(x=x_data, height=list(symbol_data["volume"]))
            
            # Met à jour les marqueurs de signaux
            if self.show_signals:
                self._update_signal_markers()
            
            # Met à jour les marqueurs de trades
            if self.show_trades:
                self._update_trade_markers()
            
            # Auto-scale si activé
            if self.auto_scale:
                self.price_plot.autoRange()
                if self.show_volume:
                    self.volume_plot.autoRange()
            
            # Met à jour le titre avec les dernières données
            if symbol_data["close"]:
                last_price = symbol_data["close"][-1]
                self.price_plot.setTitle(f"{self.current_symbol} - {last_price:.8f} USDT")
                
        except Exception as e:
            self.logger.error(f"Erreur mise à jour graphique: {e}")

    def _update_signal_markers(self):
        """Met à jour les marqueurs de signaux"""
        try:
            signals = self.signal_markers[self.current_symbol]
            if not signals:
                return
                
            symbol_data = self.chart_data[self.current_symbol]
            timestamps = list(symbol_data["timestamps"])
            
            buy_x, buy_y = [], []
            sell_x, sell_y = [], []
            
            for signal in signals[-100:]:  # Limite aux 100 derniers
                # Trouve l'index correspondant au timestamp
                signal_time = int(signal["timestamp"].timestamp() * 1000)
                
                # Trouve l'index le plus proche
                closest_idx = self._find_closest_timestamp_index(timestamps, signal_time)
                if closest_idx is not None:
                    price = signal.get("price", 0)
                    if price == 0 and closest_idx < len(symbol_data["close"]):
                        price = symbol_data["close"][closest_idx]
                    
                    if signal["type"] == "BUY":
                        buy_x.append(closest_idx)
                        buy_y.append(price)
                    else:
                        sell_x.append(closest_idx)
                        sell_y.append(price)
            
            # Met à jour les scatter plots
            self.buy_signals_scatter.setData(x=buy_x, y=buy_y)
            self.sell_signals_scatter.setData(x=sell_x, y=sell_y)
            
        except Exception as e:
            self.logger.error(f"Erreur mise à jour marqueurs signaux: {e}")

    def _update_trade_markers(self):
        """Met à jour les marqueurs de trades"""
        try:
            trades = self.trade_markers[self.current_symbol]
            if not trades:
                return
                
            symbol_data = self.chart_data[self.current_symbol]
            timestamps = list(symbol_data["timestamps"])
            
            buy_x, buy_y = [], []
            sell_x, sell_y = [], []
            
            for trade in trades[-100:]:  # Limite aux 100 derniers
                # Trouve l'index correspondant au timestamp
                trade_time = int(trade["timestamp"].timestamp() * 1000)
                
                closest_idx = self._find_closest_timestamp_index(timestamps, trade_time)
                if closest_idx is not None:
                    if trade["side"].lower() == "buy":
                        buy_x.append(closest_idx)
                        buy_y.append(trade["price"])
                    else:
                        sell_x.append(closest_idx)
                        sell_y.append(trade["price"])
            
            # Met à jour les scatter plots
            self.buy_trades_scatter.setData(x=buy_x, y=buy_y)
            self.sell_trades_scatter.setData(x=sell_x, y=sell_y)
            
        except Exception as e:
            self.logger.error(f"Erreur mise à jour marqueurs trades: {e}")

    def _find_closest_timestamp_index(self, timestamps: List[int], target_time: int) -> Optional[int]:
        """Trouve l'index du timestamp le plus proche"""
        if not timestamps:
            return None
            
        # Recherche binaire pour l'efficacité
        left, right = 0, len(timestamps) - 1
        closest_idx = 0
        min_diff = abs(timestamps[0] - target_time)
        
        while left <= right:
            mid = (left + right) // 2
            diff = abs(timestamps[mid] - target_time)
            
            if diff < min_diff:
                min_diff = diff
                closest_idx = mid
            
            if timestamps[mid] < target_time:
                left = mid + 1
            else:
                right = mid - 1
        
        return closest_idx

    def _on_symbol_changed(self, symbol: str):
        """Gère le changement de symbole"""
        if symbol != self.current_symbol:
            self.current_symbol = symbol
            self._clear_chart()
            self.symbol_changed.emit(symbol)
            self.logger.info(f"Symbole changé: {symbol}")

    def _on_timeframe_changed(self, timeframe: str):
        """Gère le changement de timeframe"""
        if timeframe != self.current_timeframe:
            self.current_timeframe = timeframe
            self._clear_chart()
            self.timeframe_changed.emit(timeframe)
            self.logger.info(f"Timeframe changé: {timeframe}")

    def _on_points_changed(self, points: int):
        """Gère le changement du nombre de points"""
        self.max_points = points
        # Redimensionne les deques existantes
        for symbol_data in self.chart_data.values():
            for key in symbol_data:
                symbol_data[key] = deque(symbol_data[key], maxlen=points)

    def _toggle_volume(self, checked: bool):
        """Active/désactive l'affichage du volume"""
        self.show_volume = checked
        self.volume_plot.setVisible(checked)

    def _toggle_signals(self, checked: bool):
        """Active/désactive l'affichage des signaux"""
        self.show_signals = checked
        self.buy_signals_scatter.setVisible(checked)
        self.sell_signals_scatter.setVisible(checked)

    def _toggle_trades(self, checked: bool):
        """Active/désactive l'affichage des trades"""
        self.show_trades = checked
        self.buy_trades_scatter.setVisible(checked)
        self.sell_trades_scatter.setVisible(checked)

    def _toggle_autoscale(self, checked: bool):
        """Active/désactive l'auto-scale"""
        self.auto_scale = checked

    def _clear_chart(self):
        """Efface les données du graphique actuel"""
        try:
            # Efface les courbes
            self.price_curve.setData([], [])
            self.high_curve.setData([], [])
            self.low_curve.setData([], [])
            self.volume_bars.setOpts(x=[], height=[])
            
            # Efface les marqueurs
            self.buy_signals_scatter.setData([], [])
            self.sell_signals_scatter.setData([], [])
            self.buy_trades_scatter.setData([], [])
            self.sell_trades_scatter.setData([], [])
            
        except Exception as e:
            self.logger.error(f"Erreur effacement graphique: {e}")

    def _reset_chart(self):
        """Remet à zéro le graphique"""
        try:
            # Efface toutes les données du symbole actuel
            if self.current_symbol in self.chart_data:
                del self.chart_data[self.current_symbol]
            if self.current_symbol in self.signal_markers:
                del self.signal_markers[self.current_symbol]
            if self.current_symbol in self.trade_markers:
                del self.trade_markers[self.current_symbol]
                
            self._clear_chart()
            self.logger.info(f"Graphique reset pour {self.current_symbol}")
            
        except Exception as e:
            self.logger.error(f"Erreur reset graphique: {e}")

    # Méthodes publiques pour compatibilité et usage externe
    def update_data(self, price_data: Dict):
        """Met à jour les données (pour compatibilité)"""
        try:
            if price_data.get("symbol") != self.current_symbol:
                return
                
            symbol_data = self.chart_data[self.current_symbol]
            
            symbol_data["timestamps"].append(price_data["timestamp"])
            symbol_data["open"].append(price_data["open"])
            symbol_data["high"].append(price_data["high"])
            symbol_data["low"].append(price_data["low"])
            symbol_data["close"].append(price_data["close"])
            symbol_data["volume"].append(price_data["volume"])
            
        except Exception as e:
            self.logger.error(f"Erreur mise à jour données externes: {e}")

    def add_signal_marker(self, symbol: str, signal_type: str, price: float):
        """Ajoute un marqueur de signal (pour compatibilité)"""
        if symbol == self.current_symbol:
            signal_data = {
                "timestamp": datetime.now(),
                "price": price,
                "type": signal_type,
                "confidence": 1.0,
                "strategy": "Manual",
                "reason": "Manual signal"
            }
            self.signal_markers[symbol].append(signal_data)

    def add_trade_marker(self, trade_data: Dict):
        """Ajoute un marqueur de trade (pour compatibilité)"""
        symbol = trade_data.get("symbol")
        if symbol == self.current_symbol:
            marker_data = {
                "timestamp": datetime.now(),
                "price": trade_data.get("price", 0),
                "quantity": trade_data.get("quantity", 0),
                "side": trade_data.get("side", "buy"),
                "commission": trade_data.get("commission", 0)
            }
            self.trade_markers[symbol].append(marker_data)

    def get_current_symbol(self) -> str:
        """Retourne le symbole actuellement affiché"""
        return self.current_symbol

    def get_current_timeframe(self) -> str:
        """Retourne le timeframe actuellement sélectionné"""
        return self.current_timeframe

    def set_symbol(self, symbol: str):
        """Change le symbole affiché"""
        if symbol in [self.symbol_selector.itemText(i) for i in range(self.symbol_selector.count())]:
            self.symbol_selector.setCurrentText(symbol)
        else:
            self.symbol_selector.addItem(symbol)
            self.symbol_selector.setCurrentText(symbol)