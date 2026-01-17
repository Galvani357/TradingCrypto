"""
Chargeur de configuration dynamique
Gestion centralisée des paramètres depuis les fichiers de config
"""

import os
import json
import yaml
from typing import Dict, Any, Optional, Union, List
from dataclasses import dataclass
from datetime import datetime
import threading
from pathlib import Path
import importlib

from core.message_bus import message_bus
from core.event_types import EventType, SystemErrorEvent, Priority
from utils.logger import get_logger


@dataclass
class ConfigChange:
    """Information sur un changement de configuration"""
    section: str
    key: str
    old_value: Any
    new_value: Any
    timestamp: datetime
    source: str = "unknown"


class ConfigLoader:
    """
    Chargeur de configuration centralisé
    Gère le chargement et la mise à jour dynamique des configurations
    """
    
    def __init__(self):
        self.logger = get_logger(__name__)
        
        # Configuration chargée
        self._config: Dict[str, Any] = {}
        
        # Historique des changements
        self._change_history: List[ConfigChange] = []
        self._max_history_size = 500
        
        # Surveillance des fichiers
        self._file_watchers: Dict[str, float] = {}  # fichier -> dernière modification
        self._watch_enabled = True
        
        # Thread safety
        self._lock = threading.RLock()
        
        # Message bus
        self._message_bus = message_bus
        
        # Chemins de configuration
        self._config_dir = Path("config")
        self._env_file = Path(".env")
        
        # Configuration par défaut
        self._default_config = self._get_default_config()
        
    def _get_default_config(self) -> Dict[str, Any]:
        """Retourne la configuration par défaut"""
        return {
            "general": {
                "debug": True,
                "log_level": "INFO",
                "max_ram_usage_gb": 5.0,
                "max_cpu_usage_percent": 60.0
            },
            "trading": {
                "paper_trading": True,
                "live_trading": False,
                "default_exchange": "binance"
            },
            "strategies": {
                "active_strategies": [
                    "advanced_pump_detection",
                    "dynamic_support_resistance"
                ]
            },
            "risk": {
                "max_position_size_percent": 0.05,
                "max_daily_loss_percent": 0.05
            }
        }
        
    async def start(self):
        """Démarre le chargeur de configuration"""
        self.logger.info("Starting configuration loader...")
        
        try:
            # Charge la configuration initiale
            await self._load_all_configurations()
            
            # Démarre la surveillance des fichiers
            if self._watch_enabled:
                await self._start_file_watching()
                
            self.logger.info("Configuration loader started successfully")
            
        except Exception as e:
            self.logger.error(f"Failed to start configuration loader: {e}")
            raise
            
    async def stop(self):
        """Arrête le chargeur de configuration"""
        self.logger.info("Stopping configuration loader...")
        self._watch_enabled = False
        
    async def _load_all_configurations(self):
        """Charge toutes les configurations"""
        with self._lock:
            # Commence avec la configuration par défaut
            self._config = self._default_config.copy()
            
            # Charge les variables d'environnement
            await self._load_environment_variables()
            
            # Charge les fichiers de configuration
            await self._load_config_files()
            
            # Valide la configuration
            await self._validate_configuration()
            
            self.logger.info("All configurations loaded successfully")
            
    async def _load_environment_variables(self):
        """Charge les variables d'environnement"""
        try:
            if self._env_file.exists():
                # Charge le fichier .env s'il existe
                with open(self._env_file, 'r') as f:
                    for line in f:
                        line = line.strip()
                        if line and not line.startswith('#'):
                            key, value = line.split('=', 1)
                            os.environ[key.strip()] = value.strip()
                            
            # Variables d'environnement importantes
            env_mappings = {
                "DEBUG": ("general", "debug", bool),
                "LOG_LEVEL": ("general", "log_level", str),
                "PAPER_TRADING": ("trading", "paper_trading", bool),
                "LIVE_TRADING": ("trading", "live_trading", bool),
                "DEFAULT_EXCHANGE": ("trading", "default_exchange", str),
                "MAX_RAM_USAGE_GB": ("general", "max_ram_usage_gb", float),
                "MAX_CPU_USAGE_PERCENT": ("general", "max_cpu_usage_percent", float)
            }
            
            for env_var, (section, key, value_type) in env_mappings.items():
                env_value = os.getenv(env_var)
                if env_value is not None:
                    try:
                        if value_type == bool:
                            parsed_value = env_value.lower() in ('true', '1', 'yes', 'on')
                        else:
                            parsed_value = value_type(env_value)
                            
                        if section not in self._config:
                            self._config[section] = {}
                        self._config[section][key] = parsed_value
                        
                    except ValueError as e:
                        self.logger.warning(f"Invalid value for {env_var}: {env_value}")
                        
        except Exception as e:
            self.logger.error(f"Error loading environment variables: {e}")
            
    async def _load_config_files(self):
        """Charge les fichiers de configuration"""
        if not self._config_dir.exists():
            self.logger.warning(f"Config directory {self._config_dir} does not exist")
            return
            
        # Fichiers de configuration à charger
        config_files = {
            "settings.py": "general", 
            "exchanges_config.py": "exchanges",
            "strategies_config.py": "strategies", 
            "risk_config.py": "risk"
        }
        
        for filename, section in config_files.items():
            file_path = self._config_dir / filename
            
            try:
                if file_path.exists():
                    await self._load_config_file(file_path, section)
                    
                    # Enregistre pour surveillance
                    self._file_watchers[str(file_path)] = file_path.stat().st_mtime
                    
            except Exception as e:
                self.logger.error(f"Error loading config file {filename}: {e}")
                
    async def _load_config_file(self, file_path: Path, section: str):
        """Charge un fichier de configuration spécifique"""
        self.logger.debug(f"Loading config file: {file_path}")
        
        if file_path.suffix == '.json':
            await self._load_json_config(file_path, section)
        elif file_path.suffix in ['.yml', '.yaml']:
            await self._load_yaml_config(file_path, section)
        elif file_path.suffix == '.py':
            await self._load_python_config(file_path, section)
        else:
            self.logger.warning(f"Unsupported config file format: {file_path}")
            
    async def _load_json_config(self, file_path: Path, section: str):
        """Charge un fichier JSON"""
        try:
            with open(file_path, 'r', encoding='utf-8') as f:
                data = json.load(f)
                self._config[section] = data
        except Exception as e:
            self.logger.error(f"Error loading JSON config {file_path}: {e}")
            
    async def _load_yaml_config(self, file_path: Path, section: str):
        """Charge un fichier YAML"""
        try:
            import yaml
            with open(file_path, 'r', encoding='utf-8') as f:
                data = yaml.safe_load(f)
                self._config[section] = data
        except ImportError:
            self.logger.error("PyYAML not installed, cannot load YAML configs")
        except Exception as e:
            self.logger.error(f"Error loading YAML config {file_path}: {e}")
            
    async def _load_python_config(self, file_path: Path, section: str):
        """Charge un module Python de configuration"""
        try:
            # Construit le nom du module relatif
            module_name = f"config.{file_path.stem}"
            # Importe le module
            module = importlib.import_module(module_name)
            
            # Extrait les variables de configuration
            config_data = {}
            
            for attr_name in dir(module):
                if not attr_name.startswith('_'):
                    attr_value = getattr(module, attr_name)
                    
                    # Ignore les imports et fonctions
                    if not callable(attr_value) and not isinstance(attr_value, type):
                        # Convertit les objets Pydantic en dict
                        if hasattr(attr_value, 'dict'):
                            config_data[attr_name] = attr_value.dict()
                        else:
                            config_data[attr_name] = attr_value
                            
            if config_data:
                self._config[section] = config_data
                
            self.logger.debug(f"Loaded Python config from {file_path}")
            
        except Exception as e:
            self.logger.error(f"Error loading Python config {file_path}: {e}")
            
    async def _validate_configuration(self):
        """Valide la configuration chargée"""
        errors = []
        
        # Validation générale
        general_config = self._config.get("general", {})
        
        if general_config.get("max_ram_usage_gb", 0) > 8:
            errors.append("max_ram_usage_gb cannot exceed 8GB")
            
        if general_config.get("max_cpu_usage_percent", 0) > 100:
            errors.append("max_cpu_usage_percent cannot exceed 100%")
            
        # Validation trading
        trading_config = self._config.get("trading", {})
        
        if trading_config.get("paper_trading") and trading_config.get("live_trading"):
            errors.append("Cannot enable both paper_trading and live_trading")
            
        # Validation stratégies
        strategies_config = self._config.get("strategies", {})
        active_strategies = strategies_config.get("active_strategies", [])
        
        if not active_strategies:
            errors.append("At least one strategy must be active")
            
        # Validation risques
        risk_config = self._config.get("risk", {})
        
        max_position = risk_config.get("max_position_size_percent", 0)
        if max_position > 0.1:  # 10%
            errors.append("max_position_size_percent cannot exceed 10%")
            
        if errors:
            error_msg = "Configuration validation errors: " + "; ".join(errors)
            self.logger.error(error_msg)
            
            # Publie une erreur système
            error_event = SystemErrorEvent(
                source="config_loader",
                component="validation",
                error_type="ConfigValidationError",
                error_message=error_msg,
                priority=Priority.HIGH
            )
            await self._message_bus.publish(error_event)
            
            raise ValueError(error_msg)
            
    async def _start_file_watching(self):
        """Démarre la surveillance des fichiers de configuration avec watchdog"""
        try:
            from watchdog.observers import Observer
            from watchdog.events import FileSystemEventHandler
        except ImportError:
            self.logger.error("Le module watchdog n'est pas installé. Installez-le avec 'pip install watchdog'.")
            return

        import threading
        import time

        config_files = set(self._file_watchers.keys())
        loader = self

        class ConfigFileEventHandler(FileSystemEventHandler):
            def on_modified(self, event):
                if event.is_directory:
                    return
                if event.src_path.replace("/", "\\") in config_files or event.src_path.replace("\\", "/") in config_files:
                    loader.logger.info(f"Config file changed (watchdog): {event.src_path}")
                    # Recharge le fichier modifié (doit être lancé dans l'event loop)
                    import asyncio
                    loop = asyncio.get_event_loop()
                    loop.create_task(loader._reload_config_file(event.src_path))

        event_handler = ConfigFileEventHandler()
        observer = Observer()
        observer.schedule(event_handler, str(self._config_dir), recursive=False)
        observer_thread = threading.Thread(target=observer.start, daemon=True)
        observer_thread.start()
        self.logger.info("File watching started with watchdog.")
        
    async def _check_file_changes(self):
        """Vérifie les changements dans les fichiers surveillés"""
        for file_path, last_mtime in self._file_watchers.items():
            try:
                if os.path.exists(file_path):
                    current_mtime = os.path.getmtime(file_path)
                    
                    if current_mtime > last_mtime:
                        self.logger.info(f"Config file changed: {file_path}")
                        await self._reload_config_file(file_path)
                        self._file_watchers[file_path] = current_mtime
                        
            except Exception as e:
                self.logger.error(f"Error checking file {file_path}: {e}")
                
    async def _reload_config_file(self, file_path: str):
        """Recharge un fichier de configuration spécifique"""
        try:
            # Détermine la section à partir du nom de fichier
            path_obj = Path(file_path)
            section_mapping = {
                "settings.py": "general",
                "exchanges_config.py": "exchanges", 
                "strategies_config.py": "strategies",
                "risk_config.py": "risk"
            }
            
            section = section_mapping.get(path_obj.name)
            if not section:
                return
                
            # Sauvegarde l'ancienne configuration
            old_config = self._config.get(section, {}).copy()
            
            # Recharge le fichier
            await self._load_config_file(path_obj, section)
            
            # Compare et enregistre les changements
            new_config = self._config.get(section, {})
            await self._record_config_changes(section, old_config, new_config)
            
            self.logger.info(f"Reloaded configuration from {file_path}")
            
        except Exception as e:
            self.logger.error(f"Error reloading config file {file_path}: {e}")
            
    async def _record_config_changes(self, section: str, old_config: Dict, new_config: Dict):
        """Enregistre les changements de configuration"""
        changes = []
        
        # Trouve les différences
        all_keys = set(old_config.keys()) | set(new_config.keys())
        
        for key in all_keys:
            old_value = old_config.get(key)
            new_value = new_config.get(key)
            
            if old_value != new_value:
                change = ConfigChange(
                    section=section,
                    key=key,
                    old_value=old_value,
                    new_value=new_value,
                    timestamp=datetime.utcnow(),
                    source="file_watch"
                )
                
                changes.append(change)
                self._change_history.append(change)
                
        # Limite l'historique
        if len(self._change_history) > self._max_history_size:
            self._change_history = self._change_history[-self._max_history_size:]
            
        # Log et publie les changements
        for change in changes:
            self.logger.info(
                f"Config changed: {change.section}.{change.key} "
                f"'{change.old_value}' -> '{change.new_value}'"
            )
            
        if changes:
            # Publie un événement de changement de configuration
            # (à implémenter dans event_types si nécessaire)
            pass
            
    # === MÉTHODES PUBLIQUES ===
    
    def get_config(self, section: Optional[str] = None, key: Optional[str] = None) -> Any:
        """
        Récupère une valeur de configuration
        
        Args:
            section: Section de configuration (None = toute la config)
            key: Clé spécifique (None = toute la section)
            
        Returns:
            Valeur de configuration ou None si non trouvée
        """
        with self._lock:
            if section is None:
                return self._config.copy()
                
            section_config = self._config.get(section, {})
            
            if key is None:
                return section_config.copy()
                
            return section_config.get(key)
            
    def set_config(self, section: str, key: str, value: Any, source: str = "api"):
        """
        Met à jour une valeur de configuration
        
        Args:
            section: Section de configuration
            key: Clé à mettre à jour
            value: Nouvelle valeur
            source: Source du changement
        """
        with self._lock:
            if section not in self._config:
                self._config[section] = {}
                
            old_value = self._config[section].get(key)
            self._config[section][key] = value
            
            # Enregistre le changement
            change = ConfigChange(
                section=section,
                key=key,
                old_value=old_value,
                new_value=value,
                timestamp=datetime.utcnow(),
                source=source
            )
            
            self._change_history.append(change)
            
            if len(self._change_history) > self._max_history_size:
                self._change_history = self._change_history[-self._max_history_size:]
                
            self.logger.info(
                f"Config updated: {section}.{key} = {value} (source: {source})"
            )
            
    def update_section(self, section: str, config_dict: Dict[str, Any], source: str = "api"):
        """Met à jour une section complète de configuration"""
        with self._lock:
            old_section = self._config.get(section, {}).copy()
            
            if section not in self._config:
                self._config[section] = {}
                
            self._config[section].update(config_dict)
            
            # Enregistre les changements
            for key, value in config_dict.items():
                old_value = old_section.get(key)
                if old_value != value:
                    change = ConfigChange(
                        section=section,
                        key=key,
                        old_value=old_value,
                        new_value=value,
                        timestamp=datetime.utcnow(),
                        source=source
                    )
                    self._change_history.append(change)
                    
            self.logger.info(f"Config section {section} updated (source: {source})")
            
    def get_change_history(self, count: int = 100) -> List[ConfigChange]:
        """Récupère l'historique des changements"""
        with self._lock:
            return self._change_history[-count:]
            
    def export_config(self, file_path: str, format: str = "json"):
        """Exporte la configuration vers un fichier"""
        try:
            with self._lock:
                config_to_export = self._config.copy()
                
            if format.lower() == "json":
                with open(file_path, 'w', encoding='utf-8') as f:
                    json.dump(config_to_export, f, indent=2, default=str)
            elif format.lower() == "yaml":
                import yaml
                with open(file_path, 'w', encoding='utf-8') as f:
                    yaml.dump(config_to_export, f, default_flow_style=False)
            else:
                raise ValueError(f"Unsupported export format: {format}")
                
            self.logger.info(f"Configuration exported to {file_path}")
            
        except Exception as e:
            self.logger.error(f"Error exporting configuration: {e}")
            raise
            
    def import_config(self, file_path: str, section: Optional[str] = None):
        """Importe une configuration depuis un fichier"""
        try:
            path_obj = Path(file_path)
            
            if not path_obj.exists():
                raise FileNotFoundError(f"Config file not found: {file_path}")
                
            # Charge selon le format
            if path_obj.suffix == '.json':
                with open(file_path, 'r', encoding='utf-8') as f:
                    imported_config = json.load(f)
            elif path_obj.suffix in ['.yml', '.yaml']:
                import yaml
                with open(file_path, 'r', encoding='utf-8') as f:
                    imported_config = yaml.safe_load(f)
            else:
                raise ValueError(f"Unsupported import format: {path_obj.suffix}")
                
            with self._lock:
                if section:
                    # Importe dans une section spécifique
                    self.update_section(section, imported_config, "import")
                else:
                    # Importe toute la configuration
                    for sect, config in imported_config.items():
                        self.update_section(sect, config, "import")
                        
            self.logger.info(f"Configuration imported from {file_path}")
            
        except Exception as e:
            self.logger.error(f"Error importing configuration: {e}")
            raise
            
    def reset_to_defaults(self):
        """Remet la configuration aux valeurs par défaut"""
        with self._lock:
            old_config = self._config.copy()
            self._config = self._default_config.copy()
            
            self.logger.info("Configuration reset to defaults")
            
    def is_valid(self) -> bool:
        """Vérifie si la configuration actuelle est valide"""
        try:
            # Cette méthode devrait être async mais on fait une version simple
            # Pour une validation complète, appeler _validate_configuration()
            
            general = self._config.get("general", {})
            if general.get("max_ram_usage_gb", 0) > 8:
                return False
                
            trading = self._config.get("trading", {})
            if trading.get("paper_trading") and trading.get("live_trading"):
                return False
                
            return True
            
        except Exception:
            return False
            
    def get_summary(self) -> Dict[str, Any]:
        """Retourne un résumé de la configuration"""
        with self._lock:
            return {
                "sections": list(self._config.keys()),
                "total_keys": sum(len(section) for section in self._config.values()),
                "watched_files": len(self._file_watchers),
                "changes_count": len(self._change_history),
                "last_change": self._change_history[-1].timestamp.isoformat() if self._change_history else None,
                "valid": self.is_valid()
            }
