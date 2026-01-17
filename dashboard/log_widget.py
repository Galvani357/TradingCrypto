from PyQt6.QtWidgets import (QWidget, QVBoxLayout, QHBoxLayout, QTableWidget,
                           QTableWidgetItem, QPushButton, QComboBox, QLabel,
                           QHeaderView, QCheckBox, QFileDialog, QMessageBox)
from PyQt6.QtCore import Qt, QTimer, pyqtSignal
from PyQt6.QtGui import QColor
from datetime import datetime
import queue
from pathlib import Path
import json

# Import de ton architecture
from core.event_types import (
    EventType, SystemErrorEvent, AlertEvent, InfoAlertEvent, 
    WarningAlertEvent, ErrorAlertEvent, CriticalAlertEvent
)
from utils.logger import get_logger


class LogWidget(QWidget):
    """Widget des logs adapté pour ton système de message bus"""
    
    # Signal Qt pour thread safety
    log_received = pyqtSignal(dict)
    
    def __init__(self, message_bus, max_entries=2000):
        super().__init__()
        self.message_bus = message_bus
        self.max_entries = max_entries
        self.logger = get_logger(__name__)
        
        # Queue thread-safe pour les logs
        self.log_queue = queue.Queue()
        
        # Couleurs par niveau
        self.log_colors = {
            "CRITICAL": QColor("#FF4444"),  # Rouge vif
            "ERROR": QColor("#FF6B6B"),     # Rouge
            "WARNING": QColor("#FFD93D"),   # Jaune
            "INFO": QColor("#6BCB77"),      # Vert
            "DEBUG": QColor("#4D96FF"),     # Bleu
            "TRADE": QColor("#9C27B0"),     # Violet pour les trades
            "SIGNAL": QColor("#FF9800")     # Orange pour les signaux
        }
        
        # Historique des logs
        self.log_history = []
        
        # Composants uniques pour le filtre
        self.known_components = set(["System", "Trading", "Strategy", "Risk", "Data"])
        
        self._init_ui()
        self._setup_subscriptions()
        self._setup_timers()
        
        # Connecte le signal Qt
        self.log_received.connect(self._add_log_to_table)

    def _init_ui(self):
        """Initialise l'interface utilisateur"""
        layout = QVBoxLayout()

        # Contrôles en haut
        controls_layout = QHBoxLayout()

        # Filtre par niveau
        controls_layout.addWidget(QLabel("Niveau:"))
        self.level_filter = QComboBox()
        self.level_filter.addItems([
            "Tous", "CRITICAL", "ERROR", "WARNING", "INFO", "DEBUG", "TRADE", "SIGNAL"
        ])
        self.level_filter.currentTextChanged.connect(self._apply_filters)
        controls_layout.addWidget(self.level_filter)

        # Filtre par composant
        controls_layout.addWidget(QLabel("Composant:"))
        self.component_filter = QComboBox()
        self.component_filter.addItem("Tous")
        for comp in sorted(self.known_components):
            self.component_filter.addItem(comp)
        self.component_filter.currentTextChanged.connect(self._apply_filters)
        controls_layout.addWidget(self.component_filter)

        # Auto-scroll
        self.auto_scroll = QCheckBox("Auto-scroll")
        self.auto_scroll.setChecked(True)
        controls_layout.addWidget(self.auto_scroll)

        # Boutons d'action
        self.clear_btn = QPushButton("🗑 Effacer")
        self.clear_btn.clicked.connect(self.clear_logs)
        controls_layout.addWidget(self.clear_btn)

        self.save_btn = QPushButton("💾 Sauvegarder")
        self.save_btn.clicked.connect(self.save_logs_to_file)
        controls_layout.addWidget(self.save_btn)

        self.pause_btn = QPushButton("⏸ Pause")
        self.pause_btn.setCheckable(True)
        self.pause_btn.clicked.connect(self._toggle_pause)
        controls_layout.addWidget(self.pause_btn)

        layout.addLayout(controls_layout)

        # Table des logs
        self.log_table = QTableWidget()
        self.log_table.setColumnCount(4)
        self.log_table.setHorizontalHeaderLabels([
            "Horodatage", "Niveau", "Composant", "Message"
        ])

        # Configuration de la table
        header = self.log_table.horizontalHeader()
        header.setSectionResizeMode(0, QHeaderView.ResizeMode.ResizeToContents)  # Timestamp
        header.setSectionResizeMode(1, QHeaderView.ResizeMode.ResizeToContents)  # Niveau
        header.setSectionResizeMode(2, QHeaderView.ResizeMode.ResizeToContents)  # Composant
        header.setSectionResizeMode(3, QHeaderView.ResizeMode.Stretch)           # Message

        # Style de la table
        self.log_table.setAlternatingRowColors(True)
        self.log_table.setSelectionBehavior(QTableWidget.SelectionBehavior.SelectRows)
        self.log_table.setStyleSheet("""
            QTableWidget {
                gridline-color: #e0e0e0;
                background-color: #fafafa;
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

        layout.addWidget(self.log_table)
        
        # Barre d'info en bas
        info_layout = QHBoxLayout()
        self.info_label = QLabel("Logs: 0 | Filtrés: 0")
        info_layout.addWidget(self.info_label)
        info_layout.addStretch()
        
        self.status_label = QLabel("🟢 Actif")
        self.status_label.setStyleSheet("color: green; font-weight: bold;")
        info_layout.addWidget(self.status_label)
        
        layout.addLayout(info_layout)
        self.setLayout(layout)

    def _setup_subscriptions(self):
        """Configure les abonnements aux événements"""
        # S'abonne à tous les événements d'alerte
        self.message_bus.subscribe(
            self._handle_alert_event,
            [EventType.ALERT_INFO, EventType.ALERT_WARNING, 
             EventType.ALERT_ERROR, EventType.ALERT_CRITICAL],
            subscriber_name="log_widget"
        )
        
        # S'abonne aux erreurs système
        self.message_bus.subscribe(
            self._handle_system_error,
            [EventType.SYSTEM_ERROR],
            subscriber_name="log_widget"
        )
        
        # S'abonne aux signaux pour les logs de trading
        self.message_bus.subscribe(
            self._handle_trading_events,
            [EventType.SIGNAL_BUY, EventType.SIGNAL_SELL, 
             EventType.ORDER_FILLED, EventType.POSITION_OPENED, 
             EventType.POSITION_CLOSED],
            subscriber_name="log_widget"
        )

    def _setup_timers(self):
        """Configure les timers"""
        # Timer pour traiter la queue des logs
        self.process_timer = QTimer()
        self.process_timer.timeout.connect(self._process_log_queue)
        self.process_timer.start(100)  # 10 FPS
        
        # Timer pour mettre à jour les stats
        self.stats_timer = QTimer()
        self.stats_timer.timeout.connect(self._update_stats)
        self.stats_timer.start(1000)  # 1 FPS

    async def _handle_alert_event(self, event):
        """Gère les événements d'alerte"""
        try:
            level_mapping = {
                EventType.ALERT_INFO: "INFO",
                EventType.ALERT_WARNING: "WARNING", 
                EventType.ALERT_ERROR: "ERROR",
                EventType.ALERT_CRITICAL: "CRITICAL"
            }
            
            log_entry = {
                "timestamp": event.timestamp,
                "level": level_mapping.get(event.event_type, "INFO"),
                "component": event.component or "Alert",
                "message": f"{event.title}: {event.message}" if event.title else event.message
            }
            
            self._queue_log_entry(log_entry)
            
        except Exception as e:
            self.logger.error(f"Erreur traitement alerte: {e}")

    async def _handle_system_error(self, event):
        """Gère les erreurs système"""
        try:
            log_entry = {
                "timestamp": event.timestamp,
                "level": "ERROR",
                "component": event.component or "System",
                "message": f"{event.error_type}: {event.error_message}"
            }
            
            self._queue_log_entry(log_entry)
            
        except Exception as e:
            self.logger.error(f"Erreur traitement erreur système: {e}")

    async def _handle_trading_events(self, event):
        """Gère les événements de trading pour les logs"""
        try:
            if event.event_type in [EventType.SIGNAL_BUY, EventType.SIGNAL_SELL]:
                action = "ACHAT" if event.event_type == EventType.SIGNAL_BUY else "VENTE"
                log_entry = {
                    "timestamp": event.timestamp,
                    "level": "SIGNAL",
                    "component": event.strategy_name or "Strategy",
                    "message": f"Signal {action}: {event.symbol} (conf: {event.confidence:.1%}) - {event.reason}"
                }
                
            elif event.event_type == EventType.ORDER_FILLED:
                log_entry = {
                    "timestamp": event.timestamp,
                    "level": "TRADE",
                    "component": "Trading",
                    "message": f"Ordre exécuté: {event.side.upper()} {event.quantity} {event.symbol} @ {event.price}"
                }
                
            elif event.event_type == EventType.POSITION_OPENED:
                log_entry = {
                    "timestamp": event.timestamp,
                    "level": "TRADE",
                    "component": "Position",
                    "message": f"Position ouverte: {event.side.upper()} {event.quantity} {event.symbol} @ {event.entry_price}"
                }
                
            elif event.event_type == EventType.POSITION_CLOSED:
                pnl_text = f"{event.realized_pnl:+.2f}"
                log_entry = {
                    "timestamp": event.timestamp,
                    "level": "TRADE",
                    "component": "Position",
                    "message": f"Position fermée: {event.symbol} - P&L: {pnl_text} USDT ({event.close_reason})"
                }
            else:
                return
                
            self._queue_log_entry(log_entry)
            
        except Exception as e:
            self.logger.error(f"Erreur traitement événement trading: {e}")

    def _queue_log_entry(self, log_entry):
        """Ajoute une entrée à la queue (thread-safe)"""
        try:
            self.log_queue.put_nowait(log_entry)
            
            # Ajoute le composant aux filtres s'il est nouveau
            component = log_entry.get("component", "Unknown")
            if component not in self.known_components:
                self.known_components.add(component)
                self.component_filter.addItem(component)
                
        except queue.Full:
            # Queue pleine, ignore le log (évite le blocage)
            pass

    def _process_log_queue(self):
        """Traite les logs en attente"""
        if self.pause_btn.isChecked():
            return
            
        processed_count = 0
        max_process = 20  # Limite pour éviter de bloquer l'UI
        
        try:
            while not self.log_queue.empty() and processed_count < max_process:
                log_entry = self.log_queue.get_nowait()
                
                # Ajoute à l'historique
                self.log_history.append(log_entry)
                
                # Limite la taille de l'historique
                if len(self.log_history) > self.max_entries:
                    self.log_history = self.log_history[-int(self.max_entries * 0.8):]
                
                # Émet le signal Qt pour ajouter à la table
                self.log_received.emit(log_entry)
                
                processed_count += 1

        except queue.Empty:
            pass
        except Exception as e:
            self.logger.error(f"Erreur traitement queue logs: {e}")

    def _add_log_to_table(self, log_entry):
        """Ajoute une entrée à la table (thread-safe via signal Qt)"""
        try:
            # Vérifie si l'entrée passe les filtres avant d'ajouter
            if not self._entry_passes_filters(log_entry):
                return
                
            row = self.log_table.rowCount()
            
            # Limite le nombre de lignes affichées pour les performances
            max_display_rows = 1000
            if row >= max_display_rows:
                self.log_table.removeRow(0)
                row -= 1

            self.log_table.insertRow(row)

            # Timestamp
            timestamp_str = log_entry["timestamp"].strftime("%H:%M:%S.%f")[:-3]
            timestamp_item = QTableWidgetItem(timestamp_str)
            timestamp_item.setToolTip(log_entry["timestamp"].strftime("%Y-%m-%d %H:%M:%S.%f"))
            self.log_table.setItem(row, 0, timestamp_item)

            # Niveau avec couleur
            level = log_entry["level"]
            level_item = QTableWidgetItem(level)
            level_item.setForeground(self.log_colors.get(level, QColor("#000000")))
            level_item.setFont(level_item.font())
            self.log_table.setItem(row, 1, level_item)

            # Composant
            component_item = QTableWidgetItem(log_entry["component"])
            self.log_table.setItem(row, 2, component_item)

            # Message
            message_item = QTableWidgetItem(log_entry["message"])
            message_item.setToolTip(log_entry["message"])  # Tooltip pour les longs messages
            self.log_table.setItem(row, 3, message_item)

            # Auto-scroll si activé
            if self.auto_scroll.isChecked():
                self.log_table.scrollToBottom()

        except Exception as e:
            self.logger.error(f"Erreur ajout log à la table: {e}")

    def _entry_passes_filters(self, log_entry):
        """Vérifie si une entrée passe les filtres actifs"""
        level_filter = self.level_filter.currentText()
        component_filter = self.component_filter.currentText()
        
        if level_filter != "Tous" and log_entry["level"] != level_filter:
            return False
            
        if component_filter != "Tous" and log_entry["component"] != component_filter:
            return False
            
        return True

    def _apply_filters(self):
        """Applique les filtres à la table existante"""
        try:
            level_filter = self.level_filter.currentText()
            component_filter = self.component_filter.currentText()

            visible_count = 0
            for row in range(self.log_table.rowCount()):
                show_row = True

                if level_filter != "Tous":
                    level_item = self.log_table.item(row, 1)
                    if level_item and level_item.text() != level_filter:
                        show_row = False

                if component_filter != "Tous":
                    comp_item = self.log_table.item(row, 2)
                    if comp_item and comp_item.text() != component_filter:
                        show_row = False

                self.log_table.setRowHidden(row, not show_row)
                if show_row:
                    visible_count += 1

            self._update_stats()

        except Exception as e:
            self.logger.error(f"Erreur application filtres: {e}")

    def _update_stats(self):
        """Met à jour les statistiques affichées"""
        try:
            total_logs = len(self.log_history)
            visible_logs = sum(1 for row in range(self.log_table.rowCount()) 
                             if not self.log_table.isRowHidden(row))
            
            self.info_label.setText(f"Logs: {total_logs} | Affichés: {visible_logs}")
            
        except Exception as e:
            self.logger.error(f"Erreur mise à jour stats: {e}")

    def _toggle_pause(self):
        """Active/désactive la pause"""
        if self.pause_btn.isChecked():
            self.pause_btn.setText("▶ Reprendre")
            self.status_label.setText("⏸ En pause")
            self.status_label.setStyleSheet("color: orange; font-weight: bold;")
        else:
            self.pause_btn.setText("⏸ Pause")
            self.status_label.setText("🟢 Actif")
            self.status_label.setStyleSheet("color: green; font-weight: bold;")

    def clear_logs(self):
        """Efface tous les logs"""
        try:
            reply = QMessageBox.question(
                self, "Confirmation", 
                "Êtes-vous sûr de vouloir effacer tous les logs ?",
                QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No
            )
            
            if reply == QMessageBox.StandardButton.Yes:
                self.log_table.setRowCount(0)
                self.log_history.clear()
                
                # Vide aussi la queue
                while not self.log_queue.empty():
                    try:
                        self.log_queue.get_nowait()
                    except queue.Empty:
                        break
                        
                self._update_stats()
                self.logger.info("Logs effacés par l'utilisateur")
                
        except Exception as e:
            self.logger.error(f"Erreur effacement logs: {e}")

    def save_logs_to_file(self):
        """Sauvegarde les logs dans un fichier"""
        try:
            timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
            default_filename = f"trading_bot_logs_{timestamp}.txt"
            
            filename, _ = QFileDialog.getSaveFileName(
                self, "Sauvegarder les logs", default_filename,
                "Fichiers texte (*.txt);;Fichiers JSON (*.json);;Tous les fichiers (*)"
            )
            
            if filename:
                file_path = Path(filename)
                
                if file_path.suffix.lower() == '.json':
                    # Sauvegarde en JSON
                    log_data = []
                    for entry in self.log_history:
                        log_data.append({
                            "timestamp": entry["timestamp"].isoformat(),
                            "level": entry["level"],
                            "component": entry["component"],
                            "message": entry["message"]
                        })
                    
                    with open(file_path, 'w', encoding='utf-8') as f:
                        json.dump(log_data, f, indent=2, ensure_ascii=False)
                else:
                    # Sauvegarde en texte
                    with open(file_path, 'w', encoding='utf-8') as f:
                        f.write(f"# Logs du Bot de Trading - {datetime.now()}\n")
                        f.write("# Format: Horodatage | Niveau | Composant | Message\n\n")
                        
                        for entry in self.log_history:
                            timestamp_str = entry["timestamp"].strftime("%Y-%m-%d %H:%M:%S.%f")[:-3]
                            f.write(f"{timestamp_str} | {entry['level']:8} | {entry['component']:15} | {entry['message']}\n")
                
                QMessageBox.information(
                    self, "Sauvegarde", 
                    f"Logs sauvegardés avec succès:\n{file_path}"
                )
                self.logger.info(f"Logs sauvegardés: {file_path}")

        except Exception as e:
            self.logger.error(f"Erreur sauvegarde logs: {e}")
            QMessageBox.critical(
                self, "Erreur", 
                f"Erreur lors de la sauvegarde:\n{str(e)}"
            )

    def add_log_entry(self, log_entry):
        """Méthode publique pour ajouter un log (pour compatibilité)"""
        self._queue_log_entry(log_entry)

    def add_manual_log(self, level, component, message):
        """Ajoute manuellement un log"""
        log_entry = {
            "timestamp": datetime.now(),
            "level": level.upper(),
            "component": component,
            "message": message
        }
        self._queue_log_entry(log_entry)