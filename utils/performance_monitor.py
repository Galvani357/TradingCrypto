"""
Moniteur de performance système
Surveillance CPU, mémoire, latence et métriques trading
"""

import psutil
import time
import asyncio
from typing import Dict, Any, Optional, List
from datetime import datetime, timedelta
from collections import deque, defaultdict
from dataclasses import dataclass
import threading

from .logger import get_logger


@dataclass
class PerformanceMetric:
    """Métrique de performance"""
    name: str
    value: float
    unit: str
    timestamp: datetime
    component: str


class PerformanceMonitor:
    """
    Moniteur de performance système pour le bot de trading
    Surveille CPU, mémoire, latence et métriques trading
    """
    
    def __init__(self, config: Any):
        self.logger = get_logger(__name__)
        self.config = config
        
        # Temps de démarrage
        self._start_time = time.time()
        
        # Métriques système
        self._system_metrics = {
            "cpu_percent": 0.0,
            "memory_mb": 0.0,
            "memory_percent": 0.0,
            "disk_usage_percent": 0.0,
            "uptime_seconds": 0.0
        }
        
        # Métriques personnalisées
        self._custom_metrics: Dict[str, PerformanceMetric] = {}
        
        # Historique des métriques (pour alertes)
        self._metrics_history: Dict[str, deque] = defaultdict(lambda: deque(maxlen=100))
        
        # Alertes de performance
        self._performance_alerts = []
        
        # État du monitoring
        self._monitoring = False
        self._monitor_task: Optional[asyncio.Task] = None
        
        # Lock pour thread safety
        self._lock = threading.RLock()
        
        # Seuils d'alerte
        self._alert_thresholds = {
            "cpu_percent": 70.0,  # 70%
            "memory_percent": 80.0,  # 80%
            "memory_mb": 4000.0,  # 4GB
            "api_latency_ms": 5000.0,  # 5s
            "processing_latency_ms": 1000.0  # 1s
        }
        
    async def start(self):
        """Démarre le monitoring de performance"""
        if self._monitoring:
            self.logger.warning("Performance monitor already running")
            return
            
        self.logger.info("Starting performance monitor...")
        
        self._monitoring = True
        self._monitor_task = asyncio.create_task(self._monitoring_loop())
        
        self.logger.info("Performance monitor started")
        
    async def stop(self):
        """Arrête le monitoring"""
        if not self._monitoring:
            return
            
        self.logger.info("Stopping performance monitor...")
        
        self._monitoring = False
        
        if self._monitor_task:
            self._monitor_task.cancel()
            try:
                await self._monitor_task
            except asyncio.CancelledError:
                pass
                
        self.logger.info("Performance monitor stopped")
        
    async def _monitoring_loop(self):
        """Boucle principale de monitoring"""
        while self._monitoring:
            try:
                # Met à jour les métriques système
                await self._update_system_metrics()
                
                # Vérifie les seuils d'alerte
                await self._check_alert_thresholds()
                
                # Nettoie les anciennes métriques
                await self._cleanup_old_metrics()
                
                # Attend avant la prochaine itération
                await asyncio.sleep(30)  # Monitoring toutes les 30 secondes
                
            except Exception as e:
                self.logger.error(f"Error in performance monitoring loop: {e}")
                await asyncio.sleep(60)  # Pause plus longue en cas d'erreur
                
    async def _update_system_metrics(self):
        """Met à jour les métriques système"""
        try:
            # Processus actuel
            process = psutil.Process()
            
            with self._lock:
                # CPU
                self._system_metrics["cpu_percent"] = process.cpu_percent()
                
                # Mémoire
                memory_info = process.memory_info()
                self._system_metrics["memory_mb"] = memory_info.rss / 1024 / 1024
                self._system_metrics["memory_percent"] = process.memory_percent()
                
                # Disque
                try:
                    disk_usage = psutil.disk_usage('/')
                    self._system_metrics["disk_usage_percent"] = (disk_usage.used / disk_usage.total) * 100
                except:
                    self._system_metrics["disk_usage_percent"] = 0.0
                    
                # Uptime
                self._system_metrics["uptime_seconds"] = time.time() - self._start_time
                
            # Enregistre dans l'historique
            for metric_name, value in self._system_metrics.items():
                self._metrics_history[metric_name].append({
                    "value": value,
                    "timestamp": datetime.utcnow()
                })
                
        except Exception as e:
            self.logger.error(f"Error updating system metrics: {e}")
            
    async def _check_alert_thresholds(self):
        """Vérifie les seuils d'alerte"""
        try:
            current_time = datetime.utcnow()
            
            for metric_name, threshold in self._alert_thresholds.items():
                if metric_name in self._system_metrics:
                    current_value = self._system_metrics[metric_name]
                    
                    if current_value > threshold:
                        alert = {
                            "metric": metric_name,
                            "current_value": current_value,
                            "threshold": threshold,
                            "severity": "high" if current_value > threshold * 1.2 else "medium",
                            "timestamp": current_time,
                            "message": f"{metric_name} exceeded threshold: {current_value:.2f} > {threshold}"
                        }
                        
                        self._performance_alerts.append(alert)
                        
                        # Log l'alerte
                        if alert["severity"] == "high":
                            self.logger.error(alert["message"])
                        else:
                            self.logger.warning(alert["message"])
                            
                        # Limite le nombre d'alertes
                        if len(self._performance_alerts) > 100:
                            self._performance_alerts = self._performance_alerts[-50:]
                            
        except Exception as e:
            self.logger.error(f"Error checking alert thresholds: {e}")
            
    async def _cleanup_old_metrics(self):
        """Nettoie les anciennes métriques"""
        try:
            cutoff_time = datetime.utcnow() - timedelta(hours=1)
            
            with self._lock:
                # Nettoie les métriques personnalisées anciennes
                metrics_to_remove = []
                for name, metric in self._custom_metrics.items():
                    if metric.timestamp < cutoff_time:
                        metrics_to_remove.append(name)
                        
                for name in metrics_to_remove:
                    del self._custom_metrics[name]
                    
                # Nettoie les anciennes alertes
                self._performance_alerts = [
                    alert for alert in self._performance_alerts
                    if alert["timestamp"] > cutoff_time
                ]
                
        except Exception as e:
            self.logger.error(f"Error cleaning up old metrics: {e}")
            
    def record_metric(self, name: str, value: float, unit: str = "", component: str = "unknown"):
        """
        Enregistre une métrique personnalisée
        
        Args:
            name: Nom de la métrique
            value: Valeur
            unit: Unité (optionnel)
            component: Composant source
        """
        try:
            with self._lock:
                metric = PerformanceMetric(
                    name=name,
                    value=value,
                    unit=unit,
                    timestamp=datetime.utcnow(),
                    component=component
                )
                
                self._custom_metrics[f"{component}_{name}"] = metric
                
                # Ajoute à l'historique
                self._metrics_history[name].append({
                    "value": value,
                    "timestamp": metric.timestamp,
                    "component": component
                })
                
        except Exception as e:
            self.logger.error(f"Error recording metric {name}: {e}")
            
    def record_timing(self, operation: str, duration_ms: float, component: str = "unknown"):
        """Enregistre un timing d'opération"""
        self.record_metric(f"{operation}_duration", duration_ms, "ms", component)
        
        # Vérifie les seuils de latence
        if duration_ms > self._alert_thresholds.get("processing_latency_ms", 1000):
            self.logger.warning(f"Slow operation: {operation} took {duration_ms:.2f}ms in {component}")
            
    def record_counter(self, name: str, count: int, component: str = "unknown"):
        """Enregistre un compteur"""
        self.record_metric(f"{name}_count", count, "count", component)
        
    def record_gauge(self, name: str, value: float, unit: str = "", component: str = "unknown"):
        """Enregistre une jauge"""
        self.record_metric(name, value, unit, component)
        
    def get_system_metrics(self) -> Dict[str, Any]:
        """Récupère les métriques système actuelles"""
        with self._lock:
            metrics = self._system_metrics.copy()
            metrics["timestamp"] = datetime.utcnow().isoformat()
            return metrics
            
    def get_custom_metrics(self, component: Optional[str] = None) -> Dict[str, Any]:
        """Récupère les métriques personnalisées"""
        with self._lock:
            if component:
                filtered_metrics = {
                    name: metric for name, metric in self._custom_metrics.items()
                    if metric.component == component
                }
            else:
                filtered_metrics = self._custom_metrics.copy()
                
            # Convertit en format sérialisable
            result = {}
            for name, metric in filtered_metrics.items():
                result[name] = {
                    "value": metric.value,
                    "unit": metric.unit,
                    "timestamp": metric.timestamp.isoformat(),
                    "component": metric.component
                }
                
            return result
            
    def get_all_metrics(self) -> Dict[str, Any]:
        """Récupère toutes les métriques"""
        return {
            "system": self.get_system_metrics(),
            "custom": self.get_custom_metrics(),
            "alerts": self.get_recent_alerts(),
            "uptime_hours": self._system_metrics["uptime_seconds"] / 3600
        }
        
    def get_recent_alerts(self, hours: int = 1) -> List[Dict[str, Any]]:
        """Récupère les alertes récentes"""
        cutoff_time = datetime.utcnow() - timedelta(hours=hours)
        
        recent_alerts = [
            alert for alert in self._performance_alerts
            if alert["timestamp"] > cutoff_time
        ]
        
        # Convertit les timestamps pour sérialisation
        for alert in recent_alerts:
            alert["timestamp"] = alert["timestamp"].isoformat()
            
        return recent_alerts
        
    def get_metric_history(self, metric_name: str, count: int = 50) -> List[Dict[str, Any]]:
        """Récupère l'historique d'une métrique"""
        if metric_name not in self._metrics_history:
            return []
            
        history = list(self._metrics_history[metric_name])[-count:]
        
        # Convertit les timestamps
        for entry in history:
            entry["timestamp"] = entry["timestamp"].isoformat()
            
        return history
        
    def get_performance_summary(self) -> Dict[str, Any]:
        """Récupère un résumé des performances"""
        system_metrics = self.get_system_metrics()
        
        # Calcule les moyennes
        cpu_history = self._metrics_history.get("cpu_percent", [])
        memory_history = self._metrics_history.get("memory_percent", [])
        
        avg_cpu = sum(entry["value"] for entry in cpu_history) / len(cpu_history) if cpu_history else 0
        avg_memory = sum(entry["value"] for entry in memory_history) / len(memory_history) if memory_history else 0
        
        return {
            "current": {
                "cpu_percent": system_metrics["cpu_percent"],
                "memory_mb": system_metrics["memory_mb"],
                "memory_percent": system_metrics["memory_percent"]
            },
            "averages": {
                "cpu_percent": avg_cpu,
                "memory_percent": avg_memory
            },
            "uptime_hours": system_metrics["uptime_seconds"] / 3600,
            "alert_count": len(self._performance_alerts),
            "metrics_tracked": len(self._custom_metrics),
            "within_limits": {
                "cpu": system_metrics["cpu_percent"] < self._alert_thresholds["cpu_percent"],
                "memory": system_metrics["memory_mb"] < self._alert_thresholds["memory_mb"]
            }
        }
        
    def set_alert_threshold(self, metric_name: str, threshold: float):
        """Définit un seuil d'alerte personnalisé"""
        self._alert_thresholds[metric_name] = threshold
        self.logger.info(f"Alert threshold set: {metric_name} = {threshold}")
        
    def is_healthy(self) -> bool:
        """Vérifie si le système est en bonne santé"""
        metrics = self.get_system_metrics()
        
        # Vérifie les seuils critiques
        if metrics["cpu_percent"] > self._alert_thresholds["cpu_percent"]:
            return False
            
        if metrics["memory_mb"] > self._alert_thresholds["memory_mb"]:
            return False
            
        # Vérifie les alertes critiques récentes
        recent_critical_alerts = [
            alert for alert in self._performance_alerts
            if alert["severity"] == "high" and 
            (datetime.utcnow() - datetime.fromisoformat(alert["timestamp"])).seconds < 300  # 5 minutes
        ]
        
        return len(recent_critical_alerts) == 0
