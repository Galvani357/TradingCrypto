from PyQt6.QtWidgets import (
    QWidget, QVBoxLayout, QHBoxLayout, QTableWidget,
    QTableWidgetItem, QHeaderView, QPushButton, QLabel,
    QMessageBox, QMenu
)
from PyQt6.QtCore import Qt, QTimer, pyqtSignal
from PyQt6.QtGui import QColor, QContextMenuEvent, QAction
from datetime import datetime
from decimal import Decimal
from typing import Dict, Any

# Import de ton architecture
from core.event_types import (
    EventType, PositionOpenedEvent, PositionClosedEvent, PositionUpdatedEvent,
    MarketDataTickEvent, MarketDataCandleEvent, ClosePositionSignalEvent
)
from utils.logger import get_logger


class PositionsWidget(QWidget):
    """Widget des positions adapté pour ton système"""

    # Signaux Qt
    position_close_requested = pyqtSignal(str)  # position_id

    def __init__(self, message_bus):
        super().__init__()
        self.message_bus = message_bus
        self.logger = get_logger(__name__)

        # Positions actives {position_id: position_data}
        self.active_positions: Dict[str, Dict[str, Any]] = {}

        # Prix actuels pour calculer les P&L
        self.current_prices: Dict[str, Decimal] = {}

        # Statistiques
        self.stats = {
            "total_positions": 0,
            "winning_positions": 0,
            "losing_positions": 0,
            "total_pnl": Decimal("0"),
            "total_volume": Decimal("0")
        }

        self._init_ui()
        self._setup_subscriptions()
        self._setup_timers()

        # Connecte les signaux
        self.position_close_requested.connect(self._handle_close_request)

    def _create_header(self) -> QHBoxLayout:
        """Crée l'en-tête des statistiques"""
        header_layout = QHBoxLayout()
        label = QLabel(
            f"Total: {self.stats['total_positions']}  |  "
            f"Gagnantes: {self.stats['winning_positions']}  |  "
            f"Perdantes: {self.stats['losing_positions']}  |  "
            f"P&L total: {self.stats['total_pnl']}"
        )
        label.setAlignment(Qt.AlignmentFlag.AlignCenter)
        header_layout.addWidget(label)
        return header_layout

    def _init_ui(self):
        """Initialise l'interface utilisateur"""
        layout = QVBoxLayout()

        # En-tête avec statistiques
        layout.addLayout(self._create_header())

        # Table des positions
        self.positions_table = QTableWidget()
        self.positions_table.setColumnCount(10)
        self.positions_table.setHorizontalHeaderLabels([
            "Symbole", "Direction", "Quantité", "Prix d'entrée",
            "Prix actuel", "P&L", "P&L %", "Stop Loss", "Take Profit", "Durée"
        ])

        # Configuration de la table
        header = self.positions_table.horizontalHeader()
        for i, mode in enumerate([
            QHeaderView.ResizeMode.ResizeToContents,
            QHeaderView.ResizeMode.ResizeToContents,
            QHeaderView.ResizeMode.ResizeToContents,
            QHeaderView.ResizeMode.ResizeToContents,
            QHeaderView.ResizeMode.ResizeToContents,
            QHeaderView.ResizeMode.ResizeToContents,
            QHeaderView.ResizeMode.ResizeToContents,
            QHeaderView.ResizeMode.ResizeToContents,
            QHeaderView.ResizeMode.ResizeToContents,
            QHeaderView.ResizeMode.Stretch
        ]):
            header.setSectionResizeMode(i, mode)

        # Style de la table
        self.positions_table.setAlternatingRowColors(True)
        self.positions_table.setSelectionBehavior(QTableWidget.SelectionBehavior.SelectRows)
        self.positions_table.setContextMenuPolicy(Qt.ContextMenuPolicy.CustomContextMenu)
        self.positions_table.customContextMenuRequested.connect(self._show_context_menu)

        self.positions_table.setStyleSheet("""
QTableWidget {
    gridline-color: #e0e0e0;
    background-color: #fafafa;
    selection-background-color: #b3d9ff;
}
QTableWidget::item {
    padding: 4px;
}
QHeaderView::section {
    background-color: #e0e0e0;
    padding: 4px;
    font-weight: bold;
}
""")

        layout.addWidget(self.positions_table)

        # Applique le layout au widget
        self.setLayout(layout)

    def _setup_subscriptions(self):
        """Configure les connexions aux signaux"""
        self.message_bus.subscribe(
            callback=self._handle_position_open,
            event_types=[EventType.POSITION_OPENED],
            priority_filter=None,
            subscriber_name="positions_widget"
        )
        self.message_bus.subscribe(
            callback=self._handle_position_close,
            event_types=[EventType.POSITION_CLOSED],
            priority_filter=None,
            subscriber_name="positions_widget"
        )
        self.message_bus.subscribe(
            callback=self._handle_price_update,
            event_types=[EventType.MARKET_DATA_TICK, EventType.MARKET_DATA_CANDLE],
            priority_filter=None,
            subscriber_name="positions_widget"
        )

    def _setup_timers(self):
        """Configure les timers pour les mises à jour périodiques"""
        # Timer pour mettre à jour les données toutes les secondes
        self.update_timer = QTimer()
        self.update_timer.timeout.connect(self._update_table)
        self.update_timer.start(1000)  # Update every second

    def _handle_position_open(self, event: PositionOpenedEvent):
        """Gère l'ouverture d'une position"""
        try:
            position = {
                "symbol": event.symbol,
                "direction": event.side,
                "quantity": event.quantity,
                "entry_price": event.entry_price,
                "current_price": event.current_price,
                "pnl": event.unrealized_pnl,
                "opened_at": event.timestamp,
                "position_id": event.position_id,
                "strategy_name": event.strategy_name
            }
            self.active_positions[event.position_id] = position
            self._update_table()

        except Exception as e:
            self.logger.error(f"Erreur ouverture position: {e}")

    def _handle_position_close(self, event: PositionClosedEvent):
        """Gère la fermeture d'une position"""
        try:
            if event.position_id in self.active_positions:
                del self.active_positions[event.position_id]
                self._update_table()

        except Exception as e:
            self.logger.error(f"Erreur fermeture position: {e}")

    def _handle_price_update(self, event):
        """Gère les mises à jour de prix"""
        try:
            symbol = event.symbol
            
            # Traitement pour MarketDataTickEvent
            if hasattr(event, 'price'):
                price = Decimal(str(event.price))
            # Traitement pour MarketDataCandleEvent
            elif hasattr(event, 'close_price'):
                price = Decimal(str(event.close_price))
            else:
                return

            # Met à jour les positions pour ce symbole
            for position_id, position in self.active_positions.items():
                if position["symbol"] == symbol:
                    entry_price = Decimal(str(position["entry_price"]))
                    quantity = Decimal(str(position["quantity"]))

                    # Calcul du PnL
                    if position["direction"] == "long" or position["direction"] == "buy":
                        pnl = (price - entry_price) * quantity
                    else:
                        pnl = (entry_price - price) * quantity

                    position["current_price"] = price
                    position["pnl"] = pnl
            
            self._update_table()

        except Exception as e:
            self.logger.error(f"Erreur mise à jour prix: {e}")

    def _update_table(self):
        """Met à jour l'affichage de la table"""
        try:
            self.stats["total_positions"] = len(self.active_positions)
            self.stats["total_pnl"] = sum((pos.get("pnl", Decimal(0)) for pos in self.active_positions.values()), Decimal(0))

            self.positions_table.setRowCount(len(self.active_positions))

            for row, (position_id, position) in enumerate(self.active_positions.items()):
                # Symbole
                self.positions_table.setItem(row, 0, QTableWidgetItem(position["symbol"]))

                # Direction
                dir_item = QTableWidgetItem(position["direction"].upper())
                dir_item.setForeground(
                    QColor("green") if position["direction"] in ["buy", "long"] else QColor("red")
                )
                self.positions_table.setItem(row, 1, dir_item)

                # Quantité
                self.positions_table.setItem(row, 2, QTableWidgetItem(str(position["quantity"])))

                # Prix d'entrée
                self.positions_table.setItem(row, 3, QTableWidgetItem(str(position["entry_price"])))

                # Prix actuel
                self.positions_table.setItem(row, 4, QTableWidgetItem(str(position.get("current_price", ""))))

                # PnL
                pnl_item = QTableWidgetItem(f"{position.get('pnl', Decimal(0)):.8f}")
                pnl_item.setForeground(
                    QColor("green") if position.get("pnl", Decimal(0)) >= 0 else QColor("red")
                )
                self.positions_table.setItem(row, 5, pnl_item)

                # PnL %
                if position.get("entry_price"):
                    change = (position.get("pnl", Decimal(0)) / Decimal(str(position["entry_price"]))) * 100
                    pct_item = QTableWidgetItem(f"{change:.2f}%")
                    self.positions_table.setItem(row, 6, pct_item)

                # Stop Loss
                self.positions_table.setItem(row, 7, QTableWidgetItem(str(position.get("stop_loss", ""))))

                # Take Profit
                self.positions_table.setItem(row, 8, QTableWidgetItem(str(position.get("take_profit", ""))))

                # Durée
                duration = datetime.now() - position.get("opened_at", datetime.now())
                self.positions_table.setItem(row, 9, QTableWidgetItem(str(duration).split('.')[0]))

        except Exception as e:
            self.logger.error(f"Erreur mise à jour table: {e}")

    def _show_context_menu(self, pos):
        menu = QMenu(self)
        close_action = QAction("Fermer position", self)
        close_action.triggered.connect(lambda: self.position_close_requested.emit(self._get_selected_position_id()))
        menu.addAction(close_action)
        menu.exec(self.positions_table.mapToGlobal(pos))

    def _get_selected_position_id(self) -> str:
        """Récupère l'ID de la position sélectionnée"""
        current_row = self.positions_table.currentRow()
        if current_row >= 0 and current_row < len(self.active_positions):
            # Récupère l'ID de position correspondant à la ligne
            position_ids = list(self.active_positions.keys())
            return position_ids[current_row]
        return ""

    def _handle_close_request(self, position_id: str):
        """Envoie un signal pour fermer la position demandée."""
        if position_id and position_id in self.active_positions:
            close_event = ClosePositionSignalEvent(
                source="positions_widget",
                position_id=position_id,
                reason="User requested close from dashboard"
            )
            # Utilise publish_sync pour éviter les problèmes async
            self.message_bus.publish_sync(close_event)
