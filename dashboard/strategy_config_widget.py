from PyQt6.QtWidgets import (QWidget, QVBoxLayout, QHBoxLayout, QTreeWidget,
                           QTreeWidgetItem, QPushButton, QDialog, QFormLayout,
                           QLineEdit, QDoubleSpinBox, QLabel, QCheckBox,
                           QMessageBox, QTabWidget, QSpinBox, QComboBox,
                           QTextEdit, QGroupBox, QSlider, QFrame)
from PyQt6.QtCore import Qt, QTimer, pyqtSignal
from PyQt6.QtGui import QColor, QFont
from decimal import Decimal
from typing import Dict, Any, List
import json
from pathlib import Path

# Import de ton architecture
from core.event_types import EventType, SystemErrorEvent
from config.strategies_config import (
    PUMP_DETECTION_CONFIG, SUPPORT_RESISTANCE_CONFIG,
    SCALPING_ADAPTIVE_CONFIG, MEAN_REVERSION_CONFIG,
    BREAKOUT_VOLATILITY_CONFIG
)
from utils.logger import get_logger


class StrategyConfigDialog(QDialog):
    """Dialog pour configurer une stratégie individuellement"""
    
    def __init__(self, strategy_name: str, current_config: Dict[str, Any], parent=None):
        super().__init__(parent)
        self.strategy_name = strategy_name
        self.current_config = current_config
        self.config_widgets = {}
        self.logger = get_logger(__name__)
        
        self.setWindowTitle(f"Configuration - {strategy_name}")
        self.setMinimumSize(500, 600)
        self._init_ui()

    def _init_ui(self):
        """Initialise l'interface de configuration"""
        layout = QVBoxLayout()
        
        # Titre
        title_label = QLabel(f"Configuration de la stratégie: {self.strategy_name}")
        title_label.setStyleSheet("font-size: 16px; font-weight: bold; color: #2196F3; margin-bottom: 10px;")
        layout.addWidget(title_label)
        
        # Onglets par catégorie
        tabs = QTabWidget()
        
        # Onglet paramètres principaux
        main_tab = self._create_main_params_tab()
        tabs.addTab(main_tab, "Paramètres principaux")
        
        # Onglet indicateurs techniques
        indicators_tab = self._create_indicators_tab()
        tabs.addTab(indicators_tab, "Indicateurs")
        
        # Onglet gestion des risques
        risk_tab = self._create_risk_tab()
        tabs.addTab(risk_tab, "Gestion des risques")
        
        layout.addWidget(tabs)
        
        # Boutons
        buttons_layout = QHBoxLayout()
        
        # Bouton test de configuration
        test_btn = QPushButton("🧪 Tester Config")
        test_btn.clicked.connect(self._test_configuration)
        buttons_layout.addWidget(test_btn)
        
        buttons_layout.addStretch()
        
        # Boutons standard
        save_btn = QPushButton("✅ Sauvegarder")
        save_btn.clicked.connect(self.accept)
        save_btn.setStyleSheet("background-color: #4CAF50; color: white; font-weight: bold; padding: 8px;")
        
        cancel_btn = QPushButton("❌ Annuler")
        cancel_btn.clicked.connect(self.reject)
        cancel_btn.setStyleSheet("background-color: #f44336; color: white; font-weight: bold; padding: 8px;")
        
        reset_btn = QPushButton("🔄 Reset")
        reset_btn.clicked.connect(self._reset_to_defaults)
        
        buttons_layout.addWidget(reset_btn)
        buttons_layout.addWidget(save_btn)
        buttons_layout.addWidget(cancel_btn)
        
        layout.addLayout(buttons_layout)
        self.setLayout(layout)

    def _create_main_params_tab(self):
        """Crée l'onglet des paramètres principaux"""
        tab = QWidget()
        layout = QVBoxLayout()
        
        # Crée les widgets selon le type de stratégie
        if self.strategy_name == "advanced_pump_detection":
            layout.addWidget(self._create_pump_detection_section())
        elif self.strategy_name == "dynamic_support_resistance":
            layout.addWidget(self._create_support_resistance_section())
        elif self.strategy_name == "scalping_adaptive":
            layout.addWidget(self._create_scalping_section())
        elif self.strategy_name == "mean_reversion_dynamic":
            layout.addWidget(self._create_mean_reversion_section())
        elif self.strategy_name == "breakout_volatility":
            layout.addWidget(self._create_breakout_section())
        else:
            layout.addWidget(self._create_generic_section())
        
        layout.addStretch()
        tab.setLayout(layout)
        return tab

    def _create_pump_detection_section(self):
        """Section spécifique pour pump detection"""
        group = QGroupBox("Paramètres de détection de pump")
        layout = QFormLayout()
        
        # Volume spike threshold
        self.config_widgets["volume_spike_threshold"] = QDoubleSpinBox()
        self.config_widgets["volume_spike_threshold"].setRange(1.0, 10.0)
        self.config_widgets["volume_spike_threshold"].setSingleStep(0.1)
        self.config_widgets["volume_spike_threshold"].setValue(
            getattr(self.current_config, 'volume_spike_threshold', 3.0)
        )
        layout.addRow("Seuil spike volume:", self.config_widgets["volume_spike_threshold"])
        
        # Price spike threshold
        self.config_widgets["price_spike_threshold"] = QDoubleSpinBox()
        self.config_widgets["price_spike_threshold"].setRange(1.0, 20.0)
        self.config_widgets["price_spike_threshold"].setSingleStep(0.5)
        self.config_widgets["price_spike_threshold"].setValue(
            getattr(self.current_config, 'price_spike_threshold', 5.0)
        )
        layout.addRow("Seuil spike prix (%):", self.config_widgets["price_spike_threshold"])
        
        # Time window
        self.config_widgets["time_window_minutes"] = QSpinBox()
        self.config_widgets["time_window_minutes"].setRange(1, 60)
        self.config_widgets["time_window_minutes"].setValue(
            getattr(self.current_config, 'time_window_minutes', 5)
        )
        layout.addRow("Fenêtre temps (min):", self.config_widgets["time_window_minutes"])
        
        # RSI threshold
        self.config_widgets["rsi_max_threshold"] = QDoubleSpinBox()
        self.config_widgets["rsi_max_threshold"].setRange(70.0, 95.0)
        self.config_widgets["rsi_max_threshold"].setValue(
            getattr(self.current_config, 'rsi_max_threshold', 85.0)
        )
        layout.addRow("RSI max:", self.config_widgets["rsi_max_threshold"])
        
        # Cooldown
        self.config_widgets["cooldown_minutes"] = QSpinBox()
        self.config_widgets["cooldown_minutes"].setRange(5, 120)
        self.config_widgets["cooldown_minutes"].setValue(
            getattr(self.current_config, 'cooldown_minutes', 30)
        )
        layout.addRow("Cooldown (min):", self.config_widgets["cooldown_minutes"])
        
        group.setLayout(layout)
        return group

    def _create_support_resistance_section(self):
        """Section pour support/résistance"""
        group = QGroupBox("Paramètres Support/Résistance")
        layout = QFormLayout()
        
        # Lookback periods
        self.config_widgets["lookback_periods"] = QSpinBox()
        self.config_widgets["lookback_periods"].setRange(20, 200)
        self.config_widgets["lookback_periods"].setValue(
            getattr(self.current_config, 'lookback_periods', 50)
        )
        layout.addRow("Périodes de recul:", self.config_widgets["lookback_periods"])
        
        # Touch tolerance
        self.config_widgets["touch_tolerance_percent"] = QDoubleSpinBox()
        self.config_widgets["touch_tolerance_percent"].setRange(0.1, 2.0)
        self.config_widgets["touch_tolerance_percent"].setSingleStep(0.1)
        self.config_widgets["touch_tolerance_percent"].setValue(
            getattr(self.current_config, 'touch_tolerance_percent', 0.5)
        )
        layout.addRow("Tolérance touches (%):", self.config_widgets["touch_tolerance_percent"])
        
        # Min touches
        self.config_widgets["min_touches"] = QSpinBox()
        self.config_widgets["min_touches"].setRange(2, 10)
        self.config_widgets["min_touches"].setValue(
            getattr(self.current_config, 'min_touches', 2)
        )
        layout.addRow("Touches minimum:", self.config_widgets["min_touches"])
        
        group.setLayout(layout)
        return group

    def _create_scalping_section(self):
        """Section pour scalping adaptatif"""
        group = QGroupBox("Paramètres Scalping")
        layout = QFormLayout()
        
        # ATR period
        self.config_widgets["atr_period"] = QSpinBox()
        self.config_widgets["atr_period"].setRange(5, 50)
        self.config_widgets["atr_period"].setValue(
            getattr(self.current_config, 'atr_period', 14)
        )
        layout.addRow("Période ATR:", self.config_widgets["atr_period"])
        
        # ATR multiplier
        self.config_widgets["atr_multiplier"] = QDoubleSpinBox()
        self.config_widgets["atr_multiplier"].setRange(0.5, 5.0)
        self.config_widgets["atr_multiplier"].setSingleStep(0.1)
        self.config_widgets["atr_multiplier"].setValue(
            getattr(self.current_config, 'atr_multiplier', 1.5)
        )
        layout.addRow("Multiplicateur ATR:", self.config_widgets["atr_multiplier"])
        
        # Min spread
        self.config_widgets["min_spread_percent"] = QDoubleSpinBox()
        self.config_widgets["min_spread_percent"].setRange(0.01, 1.0)
        self.config_widgets["min_spread_percent"].setSingleStep(0.01)
        self.config_widgets["min_spread_percent"].setValue(
            getattr(self.current_config, 'min_spread_percent', 0.05)
        )
        layout.addRow("Spread minimum (%):", self.config_widgets["min_spread_percent"])
        
        # Max position duration
        self.config_widgets["max_position_duration_minutes"] = QSpinBox()
        self.config_widgets["max_position_duration_minutes"].setRange(5, 120)
        self.config_widgets["max_position_duration_minutes"].setValue(
            getattr(self.current_config, 'max_position_duration_minutes', 30)
        )
        layout.addRow("Durée max position (min):", self.config_widgets["max_position_duration_minutes"])
        
        group.setLayout(layout)
        return group

    def _create_mean_reversion_section(self):
        """Section pour mean reversion"""
        group = QGroupBox("Paramètres Mean Reversion")
        layout = QFormLayout()
        
        # EMA period
        self.config_widgets["ema_period"] = QSpinBox()
        self.config_widgets["ema_period"].setRange(10, 100)
        self.config_widgets["ema_period"].setValue(
            getattr(self.current_config, 'ema_period', 20)
        )
        layout.addRow("Période EMA:", self.config_widgets["ema_period"])
        
        # RSI settings
        self.config_widgets["rsi_period"] = QSpinBox()
        self.config_widgets["rsi_period"].setRange(10, 30)
        self.config_widgets["rsi_period"].setValue(
            getattr(self.current_config, 'rsi_period', 14)
        )
        layout.addRow("Période RSI:", self.config_widgets["rsi_period"])
        
        self.config_widgets["rsi_oversold"] = QDoubleSpinBox()
        self.config_widgets["rsi_oversold"].setRange(20.0, 40.0)
        self.config_widgets["rsi_oversold"].setValue(
            getattr(self.current_config, 'rsi_oversold', 30.0)
        )
        layout.addRow("RSI survente:", self.config_widgets["rsi_oversold"])
        
        self.config_widgets["rsi_overbought"] = QDoubleSpinBox()
        self.config_widgets["rsi_overbought"].setRange(60.0, 80.0)
        self.config_widgets["rsi_overbought"].setValue(
            getattr(self.current_config, 'rsi_overbought', 70.0)
        )
        layout.addRow("RSI surachat:", self.config_widgets["rsi_overbought"])
        
        group.setLayout(layout)
        return group

    def _create_breakout_section(self):
        """Section pour breakout volatilité"""
        group = QGroupBox("Paramètres Breakout")
        layout = QFormLayout()
        
        # Donchian period
        self.config_widgets["donchian_period"] = QSpinBox()
        self.config_widgets["donchian_period"].setRange(10, 50)
        self.config_widgets["donchian_period"].setValue(
            getattr(self.current_config, 'donchian_period', 20)
        )
        layout.addRow("Période Donchian:", self.config_widgets["donchian_period"])
        
        # ADX settings
        self.config_widgets["adx_period"] = QSpinBox()
        self.config_widgets["adx_period"].setRange(10, 30)
        self.config_widgets["adx_period"].setValue(
            getattr(self.current_config, 'adx_period', 14)
        )
        layout.addRow("Période ADX:", self.config_widgets["adx_period"])
        
        self.config_widgets["adx_threshold"] = QDoubleSpinBox()
        self.config_widgets["adx_threshold"].setRange(20.0, 40.0)
        self.config_widgets["adx_threshold"].setValue(
            getattr(self.current_config, 'adx_threshold', 25.0)
        )
        layout.addRow("Seuil ADX:", self.config_widgets["adx_threshold"])
        
        # Volume multiplier
        self.config_widgets["volume_multiplier"] = QDoubleSpinBox()
        self.config_widgets["volume_multiplier"].setRange(1.0, 5.0)
        self.config_widgets["volume_multiplier"].setSingleStep(0.1)
        self.config_widgets["volume_multiplier"].setValue(
            getattr(self.current_config, 'volume_multiplier', 2.0)
        )
        layout.addRow("Multiplicateur volume:", self.config_widgets["volume_multiplier"])
        
        group.setLayout(layout)
        return group

    def _create_generic_section(self):
        """Section générique pour stratégies inconnues"""
        group = QGroupBox("Paramètres Généraux")
        layout = QFormLayout()
        
        # Crée automatiquement des widgets pour tous les paramètres
        for param_name, value in vars(self.current_config).items():
            if param_name.startswith('_'):
                continue
                
            if isinstance(value, bool):
                widget = QCheckBox()
                widget.setChecked(value)
            elif isinstance(value, int):
                widget = QSpinBox()
                widget.setRange(-1000, 1000)
                widget.setValue(value)
            elif isinstance(value, float):
                widget = QDoubleSpinBox()
                widget.setRange(-1000.0, 1000.0)
                widget.setSingleStep(0.1)
                widget.setValue(value)
            else:
                widget = QLineEdit(str(value))
            
            self.config_widgets[param_name] = widget
            layout.addRow(f"{param_name}:", widget)
        
        group.setLayout(layout)
        return group

    def _create_indicators_tab(self):
        """Crée l'onglet des indicateurs techniques"""
        tab = QWidget()
        layout = QVBoxLayout()
        
        group = QGroupBox("Indicateurs Techniques")
        indicators_layout = QFormLayout()
        
        # Bollinger Bands
        self.config_widgets["bollinger_period"] = QSpinBox()
        self.config_widgets["bollinger_period"].setRange(10, 50)
        self.config_widgets["bollinger_period"].setValue(
            getattr(self.current_config, 'bollinger_period', 20)
        )
        indicators_layout.addRow("Période Bollinger:", self.config_widgets["bollinger_period"])
        
        self.config_widgets["bollinger_std"] = QDoubleSpinBox()
        self.config_widgets["bollinger_std"].setRange(1.0, 3.0)
        self.config_widgets["bollinger_std"].setSingleStep(0.1)
        self.config_widgets["bollinger_std"].setValue(
            getattr(self.current_config, 'bollinger_std', 2.0)
        )
        indicators_layout.addRow("Std Bollinger:", self.config_widgets["bollinger_std"])
        
        group.setLayout(indicators_layout)
        layout.addWidget(group)
        layout.addStretch()
        
        tab.setLayout(layout)
        return tab

    def _create_risk_tab(self):
        """Crée l'onglet de gestion des risques"""
        tab = QWidget()
        layout = QVBoxLayout()
        
        # Stop Loss
        sl_group = QGroupBox("Stop Loss")
        sl_layout = QFormLayout()
        
        self.config_widgets["stop_loss_percent"] = QDoubleSpinBox()
        self.config_widgets["stop_loss_percent"].setRange(0.5, 10.0)
        self.config_widgets["stop_loss_percent"].setSingleStep(0.1)
        self.config_widgets["stop_loss_percent"].setValue(
            getattr(self.current_config, 'stop_loss_percent', 3.0)
        )
        sl_layout.addRow("Stop Loss (%):", self.config_widgets["stop_loss_percent"])
        
        sl_group.setLayout(sl_layout)
        layout.addWidget(sl_group)
        
        # Take Profit
        tp_group = QGroupBox("Take Profit")
        tp_layout = QFormLayout()
        
        self.config_widgets["take_profit_percent"] = QDoubleSpinBox()
        self.config_widgets["take_profit_percent"].setRange(1.0, 20.0)
        self.config_widgets["take_profit_percent"].setSingleStep(0.1)
        self.config_widgets["take_profit_percent"].setValue(
            getattr(self.current_config, 'take_profit_percent', 8.0)
        )
        tp_layout.addRow("Take Profit (%):", self.config_widgets["take_profit_percent"])
        
        tp_group.setLayout(tp_layout)
        layout.addWidget(tp_group)
        
        layout.addStretch()
        tab.setLayout(layout)
        return tab

    def _test_configuration(self):
        """Teste la configuration actuelle"""
        try:
            config = self.get_config()
            
            # Tests de validation de base
            errors = []
            
            # Vérifie les valeurs logiques
            if "rsi_oversold" in config and "rsi_overbought" in config:
                if config["rsi_oversold"] >= config["rsi_overbought"]:
                    errors.append("RSI oversold doit être < RSI overbought")
            
            if "stop_loss_percent" in config and config["stop_loss_percent"] <= 0:
                errors.append("Stop loss doit être > 0")
            
            if "take_profit_percent" in config and config["take_profit_percent"] <= 0:
                errors.append("Take profit doit être > 0")
            
            if errors:
                QMessageBox.warning(self, "Erreurs de Configuration", "\n".join(errors))
            else:
                QMessageBox.information(self, "Test OK", "Configuration valide !")
                
        except Exception as e:
            QMessageBox.critical(self, "Erreur", f"Erreur test config: {str(e)}")

    def _reset_to_defaults(self):
        """Remet les valeurs par défaut"""
        reply = QMessageBox.question(
            self, "Confirmation",
            "Remettre tous les paramètres aux valeurs par défaut ?",
            QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No
        )
        
        if reply == QMessageBox.StandardButton.Yes:
            # Récupère la config par défaut selon la stratégie
            default_configs = {
                "advanced_pump_detection": PUMP_DETECTION_CONFIG,
                "dynamic_support_resistance": SUPPORT_RESISTANCE_CONFIG,
                "scalping_adaptive": SCALPING_ADAPTIVE_CONFIG,
                "mean_reversion_dynamic": MEAN_REVERSION_CONFIG,
                "breakout_volatility": BREAKOUT_VOLATILITY_CONFIG
            }
            
            default_config = default_configs.get(self.strategy_name)
            if default_config:
                self.current_config = default_config
                # Relance l'interface
                self.close()
                new_dialog = StrategyConfigDialog(self.strategy_name, default_config, self.parent())
                new_dialog.exec()

    def get_config(self) -> Dict[str, Any]:
        """Récupère la configuration depuis les widgets"""
        config = {}
        
        for param_name, widget in self.config_widgets.items():
            if isinstance(widget, QCheckBox):
                config[param_name] = widget.isChecked()
            elif isinstance(widget, (QSpinBox, QDoubleSpinBox)):
                config[param_name] = widget.value()
            elif isinstance(widget, QLineEdit):
                text = widget.text()
                # Essaie de convertir en nombre si possible
                try:
                    if '.' in text:
                        config[param_name] = float(text)
                    else:
                        config[param_name] = int(text)
                except ValueError:
                    config[param_name] = text
            else:
                config[param_name] = str(widget.text()) if hasattr(widget, 'text') else widget
                
        return config


class StrategyConfigWidget(QWidget):
    """Widget principal de configuration des stratégies"""
    
    # Signaux Qt
    strategy_config_changed = pyqtSignal(str, dict)  # strategy_name, config
    strategy_activated = pyqtSignal(str)  # strategy_name
    strategy_deactivated = pyqtSignal(str)  # strategy_name
    
    def __init__(self, message_bus):
        super().__init__()
        self.message_bus = message_bus
        self.logger = get_logger(__name__)
        
        # Stratégies disponibles et leurs configs
        self.available_strategies = {
            "advanced_pump_detection": {
                "name": "Détection de Pump Avancée",
                "description": "Détecte les pumps en analysant volume et momentum",
                "config": PUMP_DETECTION_CONFIG,
                "active": False,
                "weight": 1.0
            },
            "dynamic_support_resistance": {
                "name": "Support/Résistance Dynamique", 
                "description": "Identifie les niveaux S/R avec Bollinger + ATR",
                "config": SUPPORT_RESISTANCE_CONFIG,
                "active": False,
                "weight": 0.8
            },
            "scalping_adaptive": {
                "name": "Scalping Adaptatif",
                "description": "Scalping haute fréquence avec ATR",
                "config": SCALPING_ADAPTIVE_CONFIG,
                "active": False,
                "weight": 0.6
            },
            "mean_reversion_dynamic": {
                "name": "Retour Moyen Dynamique",
                "description": "Mean reversion avec EMA/RSI",
                "config": MEAN_REVERSION_CONFIG,
                "active": False,
                "weight": 0.7
            },
            "breakout_volatility": {
                "name": "Breakout Volatilité",
                "description": "Breakout avec Donchian/ADX/Volume",
                "config": BREAKOUT_VOLATILITY_CONFIG,
                "active": False,
                "weight": 0.5
            }
        }
        
        # Chemin de sauvegarde
        self.config_file = Path("config") / "dashboard_strategies.json"
        
        self._init_ui()
        self._setup_subscriptions()
        self._load_saved_configs()
        self._setup_timers()

    def _init_ui(self):
        """Initialise l'interface utilisateur"""
        layout = QVBoxLayout()

        # En-tête
        header_layout = QHBoxLayout()
        
        title_label = QLabel("⚙️ Configuration des Stratégies")
        title_label.setStyleSheet("font-size: 18px; font-weight: bold; color: #2196F3;")
        header_layout.addWidget(title_label)
        
        header_layout.addStretch()
        
        # Boutons globaux
        self.activate_all_btn = QPushButton("▶ Activer Toutes")
        self.activate_all_btn.clicked.connect(self._activate_all_strategies)
        self.activate_all_btn.setStyleSheet("background-color: #4CAF50; color: white; font-weight: bold;")
        header_layout.addWidget(self.activate_all_btn)
        
        self.deactivate_all_btn = QPushButton("⏸ Désactiver Toutes")
        self.deactivate_all_btn.clicked.connect(self._deactivate_all_strategies)
        self.deactivate_all_btn.setStyleSheet("background-color: #FF9800; color: white; font-weight: bold;")
        header_layout.addWidget(self.deactivate_all_btn)
        
        layout.addLayout(header_layout)

        # Onglets
        self.tabs = QTabWidget()
        
        # Onglet liste des stratégies
        strategies_tab = self._create_strategies_tab()
        self.tabs.addTab(strategies_tab, "Stratégies Disponibles")
        
        # Onglet poids et priorités
        weights_tab = self._create_weights_tab()
        self.tabs.addTab(weights_tab, "Poids & Priorités")
        
        # Onglet monitoring
        monitoring_tab = self._create_monitoring_tab()
        self.tabs.addTab(monitoring_tab, "Monitoring")
        
        layout.addWidget(self.tabs)
        
        # Barre de statut
        status_layout = QHBoxLayout()
        
        self.status_label = QLabel("Prêt")
        self.status_label.setStyleSheet("color: #666; font-size: 12px;")
        status_layout.addWidget(self.status_label)
        
        status_layout.addStretch()
        
        self.active_count_label = QLabel("Stratégies actives: 0/5")
        self.active_count_label.setStyleSheet("color: #2196F3; font-weight: bold;")
        status_layout.addWidget(self.active_count_label)
        
        layout.addLayout(status_layout)
        self.setLayout(layout)

    def _create_strategies_tab(self):
        """Crée l'onglet de la liste des stratégies"""
        tab = QWidget()
        layout = QVBoxLayout()

        # Table des stratégies
        self.strategies_tree = QTreeWidget()
        self.strategies_tree.setHeaderLabels([
            "Stratégie", "État", "Poids", "Description", "Actions"
        ])
        self.strategies_tree.setAlternatingRowColors(True)
        
        # Remplit la table
        self._populate_strategies_tree()
        
        # Ajuste les colonnes
        header = self.strategies_tree.header()
        header.resizeSection(0, 200)  # Nom
        header.resizeSection(1, 80)   # État
        header.resizeSection(2, 60)   # Poids
        header.resizeSection(3, 300)  # Description
        header.resizeSection(4, 150)  # Actions
        
        layout.addWidget(self.strategies_tree)
        
        # Boutons d'action
        buttons_layout = QHBoxLayout()
        
        configure_btn = QPushButton("⚙️ Configurer Sélectionnée")
        configure_btn.clicked.connect(self._configure_selected_strategy)
        buttons_layout.addWidget(configure_btn)
        
        toggle_btn = QPushButton("🔄 Activer/Désactiver")
        toggle_btn.clicked.connect(self._toggle_selected_strategy)
        buttons_layout.addWidget(toggle_btn)
        
        buttons_layout.addStretch()
        
        save_btn = QPushButton("💾 Sauvegarder Config")
        save_btn.clicked.connect(self._save_configs)
        save_btn.setStyleSheet("background-color: #2196F3; color: white; font-weight: bold;")
        buttons_layout.addWidget(save_btn)
        
        layout.addLayout(buttons_layout)
        tab.setLayout(layout)
        return tab

    def _create_weights_tab(self):
        """Crée l'onglet des poids"""
        tab = QWidget()
        layout = QVBoxLayout()
        
        # Explications
        info_label = QLabel(
            "Les poids déterminent l'importance relative de chaque stratégie "
            "lors de l'agrégation des signaux. Plus le poids est élevé, "
            "plus l'influence de la stratégie est importante."
        )
        info_label.setWordWrap(True)
        info_label.setStyleSheet("background-color: #E3F2FD; padding: 10px; border-radius: 5px; color: #1976D2;")
        layout.addWidget(info_label)
        
        # Sliders pour les poids
        self.weight_widgets = {}
        
        for strategy_id, strategy_info in self.available_strategies.items():
            group = QGroupBox(strategy_info["name"])
            group_layout = QVBoxLayout()
            
            # Slider
            weight_layout = QHBoxLayout()
            weight_layout.addWidget(QLabel("Poids:"))
            
            slider = QSlider(Qt.Orientation.Horizontal)
            slider.setRange(0, 100)
            slider.setValue(int(strategy_info["weight"] * 100))
            slider.valueChanged.connect(lambda v, sid=strategy_id: self._update_strategy_weight(sid, v/100))
            
            weight_label = QLabel(f"{strategy_info['weight']:.1f}")
            
            weight_layout.addWidget(slider)
            weight_layout.addWidget(weight_label)
            
            self.weight_widgets[strategy_id] = {
                "slider": slider,
                "label": weight_label
            }
            
            group_layout.addLayout(weight_layout)
            
            # Indicateur d'activité
            status_label = QLabel("🔴 Inactive" if not strategy_info["active"] else "🟢 Active")
            group_layout.addWidget(status_label)
            self.weight_widgets[strategy_id]["status"] = status_label
            
            group.setLayout(group_layout)
            layout.addWidget(group)
        
        layout.addStretch()
        tab.setLayout(layout)
        return tab

    def _create_monitoring_tab(self):
        """Crée l'onglet de monitoring"""
        tab = QWidget()
        layout = QVBoxLayout()
        
        # Informations temps réel (placeholder pour maintenant)
        info_label = QLabel("Monitoring des performances des stratégies (à venir)")
        info_label.setAlignment(Qt.AlignmentFlag.AlignCenter)
        info_label.setStyleSheet("color: #666; font-style: italic; padding: 20px;")
        layout.addWidget(info_label)
        
        # Logs des stratégies
        self.strategy_logs = QTextEdit()
        self.strategy_logs.setMaximumHeight(200)
        self.strategy_logs.setReadOnly(True)
        self.strategy_logs.setStyleSheet("background-color: #f5f5f5; font-family: monospace; font-size: 10px;")
        layout.addWidget(QLabel("Logs des stratégies:"))
        layout.addWidget(self.strategy_logs)
        
        layout.addStretch()
        tab.setLayout(layout)
        return tab

    def _populate_strategies_tree(self):
        """Remplit l'arbre des stratégies"""
        self.strategies_tree.clear()
        
        for strategy_id, strategy_info in self.available_strategies.items():
            item = QTreeWidgetItem(self.strategies_tree)
            item.setText(0, strategy_info["name"])
            item.setText(1, "🟢 Active" if strategy_info["active"] else "🔴 Inactive")
            item.setText(2, f"{strategy_info['weight']:.1f}")
            item.setText(3, strategy_info["description"])
            item.setText(4, "Configurer | Activer/Désactiver")
            
            # Stocke l'ID pour référence
            item.setData(0, Qt.ItemDataRole.UserRole, strategy_id)
            
            # Couleur selon l'état
            if strategy_info["active"]:
                item.setBackground(0, QColor("#E8F5E8"))
            else:
                item.setBackground(0, QColor("#FFEBEE"))

    def _setup_subscriptions(self):
        """Configure les abonnements aux événements"""
        # S'abonne aux événements de stratégies
        self.message_bus.subscribe(
            self._handle_strategy_events,
            [EventType.SYSTEM_ERROR],  # Pour les erreurs de stratégies
            subscriber_name="strategy_config_widget"
        )

    def _setup_timers(self):
        """Configure les timers"""
        # Timer pour mise à jour de l'interface
        self.update_timer = QTimer()
        self.update_timer.timeout.connect(self._update_display)
        self.update_timer.start(5000)  # Toutes les 5 secondes

    async def _handle_strategy_events(self, event):
        """Gère les événements des stratégies"""
        try:
            if isinstance(event, SystemErrorEvent) and "strategy" in event.component.lower():
                self._add_strategy_log(f"ERREUR {event.component}: {event.error_message}")
                
        except Exception as e:
            self.logger.error(f"Erreur gestion événement stratégie: {e}")

    def _configure_selected_strategy(self):
        """Configure la stratégie sélectionnée"""
        try:
            current_item = self.strategies_tree.currentItem()
            if not current_item:
                QMessageBox.information(self, "Info", "Veuillez sélectionner une stratégie")
                return
                
            strategy_id = current_item.data(0, Qt.ItemDataRole.UserRole)
            strategy_info = self.available_strategies[strategy_id]
            
            # Ouvre le dialog de configuration
            dialog = StrategyConfigDialog(
                strategy_id,
                strategy_info["config"],
                self
            )
            
            if dialog.exec() == QDialog.DialogCode.Accepted:
                # Met à jour la configuration
                new_config = dialog.get_config()
                strategy_info["config"] = self._dict_to_config_object(new_config)
                
                # Émet le signal de changement
                self.strategy_config_changed.emit(strategy_id, new_config)
                
                self._add_strategy_log(f"Configuration mise à jour: {strategy_info['name']}")
                self.status_label.setText(f"Configuration de {strategy_info['name']} mise à jour")
                
        except Exception as e:
            self.logger.error(f"Erreur configuration stratégie: {e}")
            QMessageBox.critical(self, "Erreur", f"Erreur configuration: {str(e)}")

    def _dict_to_config_object(self, config_dict: Dict[str, Any]) -> Any:
        """Convertit un dict en objet config (SimpleNamespace)"""
        from types import SimpleNamespace
        return SimpleNamespace(**config_dict)

    def _toggle_selected_strategy(self):
        """Active/désactive la stratégie sélectionnée"""
        try:
            current_item = self.strategies_tree.currentItem()
            if not current_item:
                QMessageBox.information(self, "Info", "Veuillez sélectionner une stratégie")
                return
                
            strategy_id = current_item.data(0, Qt.ItemDataRole.UserRole)
            strategy_info = self.available_strategies[strategy_id]
            
            # Inverse l'état
            strategy_info["active"] = not strategy_info["active"]
            
            # Émet le signal approprié
            if strategy_info["active"]:
                self.strategy_activated.emit(strategy_id)
                self._add_strategy_log(f"Stratégie activée: {strategy_info['name']}")
            else:
                self.strategy_deactivated.emit(strategy_id)
                self._add_strategy_log(f"Stratégie désactivée: {strategy_info['name']}")
            
            # Met à jour l'affichage
            self._populate_strategies_tree()
            self._update_weights_display()
            
        except Exception as e:
            self.logger.error(f"Erreur toggle stratégie: {e}")

    def _activate_all_strategies(self):
        """Active toutes les stratégies"""
        try:
            for strategy_id, strategy_info in self.available_strategies.items():
                if not strategy_info["active"]:
                    strategy_info["active"] = True
                    self.strategy_activated.emit(strategy_id)
            
            self._populate_strategies_tree()
            self._update_weights_display()
            self._add_strategy_log("Toutes les stratégies activées")
            
        except Exception as e:
            self.logger.error(f"Erreur activation toutes stratégies: {e}")

    def _deactivate_all_strategies(self):
        """Désactive toutes les stratégies"""
        try:
            for strategy_id, strategy_info in self.available_strategies.items():
                if strategy_info["active"]:
                    strategy_info["active"] = False
                    self.strategy_deactivated.emit(strategy_id)
            
            self._populate_strategies_tree()
            self._update_weights_display()
            self._add_strategy_log("Toutes les stratégies désactivées")
            
        except Exception as e:
            self.logger.error(f"Erreur désactivation toutes stratégies: {e}")

    def _update_strategy_weight(self, strategy_id: str, weight: float):
        """Met à jour le poids d'une stratégie"""
        try:
            self.available_strategies[strategy_id]["weight"] = weight
            self.weight_widgets[strategy_id]["label"].setText(f"{weight:.1f}")
            
            # Met à jour l'arbre
            self._populate_strategies_tree()
            
            # Émet le signal de changement
            config = vars(self.available_strategies[strategy_id]["config"])
            config["weight"] = weight
            self.strategy_config_changed.emit(strategy_id, config)
            
        except Exception as e:
            self.logger.error(f"Erreur mise à jour poids: {e}")

    def _update_weights_display(self):
        """Met à jour l'affichage des poids"""
        for strategy_id, widgets in self.weight_widgets.items():
            strategy_info = self.available_strategies[strategy_id]
            status_text = "🟢 Active" if strategy_info["active"] else "🔴 Inactive"
            widgets["status"].setText(status_text)

    def _update_display(self):
        """Met à jour l'affichage général"""
        try:
            # Compte les stratégies actives
            active_count = sum(1 for s in self.available_strategies.values() if s["active"])
            total_count = len(self.available_strategies)
            
            self.active_count_label.setText(f"Stratégies actives: {active_count}/{total_count}")
            
        except Exception as e:
            self.logger.error(f"Erreur mise à jour affichage: {e}")

    def _add_strategy_log(self, message: str):
        """Ajoute un message aux logs des stratégies"""
        timestamp = datetime.now().strftime("%H:%M:%S")
        log_entry = f"[{timestamp}] {message}"
        self.strategy_logs.append(log_entry)
        
        # Limite les logs
        if self.strategy_logs.document().lineCount() > 1000:
            cursor = self.strategy_logs.textCursor()
            cursor.movePosition(cursor.MoveOperation.Start)
            cursor.movePosition(cursor.MoveOperation.Down, cursor.MoveMode.KeepAnchor, 500)
            cursor.removeSelectedText()

    def _save_configs(self):
        """Sauvegarde les configurations"""
        try:
            # Prépare les données à sauvegarder
            save_data = {}
            for strategy_id, strategy_info in self.available_strategies.items():
                save_data[strategy_id] = {
                    "active": strategy_info["active"],
                    "weight": strategy_info["weight"],
                    "config": vars(strategy_info["config"])
                }
            
            # Crée le répertoire si nécessaire
            self.config_file.parent.mkdir(exist_ok=True)
            
            # Sauvegarde
            with open(self.config_file, 'w', encoding='utf-8') as f:
                json.dump(save_data, f, indent=2, default=str)
            
            QMessageBox.information(self, "Succès", "Configuration sauvegardée avec succès")
            self._add_strategy_log("Configuration sauvegardée")
            self.status_label.setText("Configuration sauvegardée")
            
        except Exception as e:
            self.logger.error(f"Erreur sauvegarde config: {e}")
            QMessageBox.critical(self, "Erreur", f"Erreur sauvegarde: {str(e)}")

    def _load_saved_configs(self):
        """Charge les configurations sauvegardées"""
        try:
            if not self.config_file.exists():
                return
                
            with open(self.config_file, 'r', encoding='utf-8') as f:
                saved_data = json.load(f)
            
            # Applique les configurations
            for strategy_id, saved_info in saved_data.items():
                if strategy_id in self.available_strategies:
                    strategy_info = self.available_strategies[strategy_id]
                    strategy_info["active"] = saved_info.get("active", False)
                    strategy_info["weight"] = saved_info.get("weight", 1.0)
                    
                    # Met à jour la config si elle existe
                    if "config" in saved_info:
                        strategy_info["config"] = self._dict_to_config_object(saved_info["config"])
            
            # Met à jour l'affichage
            self._populate_strategies_tree()
            self._update_weights_display()
            
            self._add_strategy_log("Configuration chargée depuis le fichier")
            
        except Exception as e:
            self.logger.error(f"Erreur chargement config: {e}")

    # Méthodes publiques pour l'intégration
    def get_active_strategies(self) -> List[str]:
        """Retourne la liste des stratégies actives"""
        return [
            strategy_id for strategy_id, strategy_info 
            in self.available_strategies.items() 
            if strategy_info["active"]
        ]

    def get_strategy_weights(self) -> Dict[str, float]:
        """Retourne les poids des stratégies"""
        return {
            strategy_id: strategy_info["weight"]
            for strategy_id, strategy_info in self.available_strategies.items()
        }

    def get_strategy_configs(self) -> Dict[str, Any]:
        """Retourne les configurations des stratégies"""
        return {
            strategy_id: vars(strategy_info["config"])
            for strategy_id, strategy_info in self.available_strategies.items()
        }