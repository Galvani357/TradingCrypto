"""
Message Bus - Communication événementielle pub/sub
Architecture découplée pour communication inter-modules
"""

import asyncio
import threading
from typing import Dict, List, Callable, Any, Optional, Set
from collections import defaultdict, deque
from datetime import datetime, timedelta
import weakref
import logging
from concurrent.futures import ThreadPoolExecutor
import time
from dataclasses import dataclass

from core.event_types import BaseEvent, EventType, Priority, SystemErrorEvent


@dataclass
class SubscriptionInfo:
    """Information sur un abonnement"""
    callback: Callable[[BaseEvent], None]
    event_types: Set[EventType]
    priority_filter: Optional[Priority] = None
    subscriber_name: str = "unknown"
    active: bool = True
    subscription_time: datetime = None
    
    def __post_init__(self):
        if self.subscription_time is None:
            self.subscription_time = datetime.utcnow()


@dataclass
class EventStats:
    """Statistiques d'événements"""
    total_published: int = 0
    total_processed: int = 0
    total_errors: int = 0
    events_per_type: Dict[EventType, int] = None
    average_processing_time: float = 0.0
    last_event_time: Optional[datetime] = None
    
    def __post_init__(self):
        if self.events_per_type is None:
            self.events_per_type = defaultdict(int)


class MessageBus:
    """
    Bus de messages événementiel avec pattern pub/sub
    Gère la communication asynchrone entre tous les modules
    """
    
    def __init__(self, max_queue_size: int = 10000, max_workers: int = 4):
        self.max_queue_size = max_queue_size
        self.max_workers = max_workers
        
        # Stockage des abonnements par type d'événement
        self._subscriptions: Dict[EventType, List[SubscriptionInfo]] = defaultdict(list)
        
        # Stockage des abonnements globaux (tous événements)
        self._global_subscriptions: List[SubscriptionInfo] = []
        
        # Queue des événements avec priorité
        self._event_queue = asyncio.PriorityQueue(maxsize=max_queue_size)
        
        # Pool de threads pour traitement
        self._executor = ThreadPoolExecutor(max_workers=max_workers)
        
        # Contrôle du bus
        self._running = False
        self._worker_tasks: List[asyncio.Task] = []
        
        # Statistiques
        self._stats = EventStats()
        
        # Historique des événements récents (pour debug)
        self._recent_events = deque(maxlen=1000)
        
        # Lock pour thread safety
        self._lock = threading.RLock()
        
        # Logger
        self._logger = logging.getLogger(__name__)
        
        # Gestionnaire d'erreurs
        self._error_handlers: List[Callable[[Exception, BaseEvent], None]] = []
        
        # Filtres d'événements
        self._event_filters: List[Callable[[BaseEvent], bool]] = []
        
    async def start(self):
        """Démarre le bus de messages"""
        if self._running:
            self._logger.warning("Message bus is already running")
            return
            
        self._running = True
        self._logger.info("Starting message bus...")
        
        # Démarre les workers de traitement
        for i in range(self.max_workers):
            task = asyncio.create_task(self._worker_loop(f"worker-{i}"))
            self._worker_tasks.append(task)
            
        # Démarre le worker de statistiques
        stats_task = asyncio.create_task(self._stats_worker())
        self._worker_tasks.append(stats_task)
        
        self._logger.info(f"Message bus started with {self.max_workers} workers")
        
    async def stop(self):
        """Arrête le bus de messages"""
        if not self._running:
            return
            
        self._logger.info("Stopping message bus...")
        self._running = False
        
        # Annule tous les workers
        for task in self._worker_tasks:
            task.cancel()
            
        # Attend la fin des tâches
        await asyncio.gather(*self._worker_tasks, return_exceptions=True)
        self._worker_tasks.clear()
        
        # Ferme le pool de threads
        self._executor.shutdown(wait=True)
        
        self._logger.info("Message bus stopped")
        
    def subscribe(
        self, 
        callback: Callable[[BaseEvent], None], 
        event_types: Optional[List[EventType]] = None,
        priority_filter: Optional[Priority] = None,
        subscriber_name: str = "unknown"
    ) -> str:
        """
        S'abonne à des types d'événements
        
        Args:
            callback: Fonction appelée pour chaque événement
            event_types: Types d'événements à écouter (None = tous)
            priority_filter: Filtre par priorité minimum
            subscriber_name: Nom du souscripteur pour debug
            
        Returns:
            ID de l'abonnement pour désabonnement
        """
        with self._lock:
            subscription = SubscriptionInfo(
                callback=callback,
                event_types=set(event_types) if event_types else set(),
                priority_filter=priority_filter,
                subscriber_name=subscriber_name
            )
            
            if event_types is None:
                # Abonnement global (tous événements)
                self._global_subscriptions.append(subscription)
                subscription_id = f"global_{len(self._global_subscriptions)}"
            else:
                # Abonnement spécifique par type
                for event_type in event_types:
                    self._subscriptions[event_type].append(subscription)
                subscription_id = f"specific_{id(subscription)}"
                
            self._logger.info(
                f"New subscription: {subscriber_name} -> {event_types or 'ALL'} "
                f"(priority: {priority_filter})"
            )
            
            return subscription_id
            
    def unsubscribe(self, subscription_id: str):
        """Désabonne un souscripteur"""
        with self._lock:
            # Recherche dans les abonnements globaux
            if subscription_id.startswith("global_"):
                idx = int(subscription_id.split("_")[1]) - 1
                if 0 <= idx < len(self._global_subscriptions):
                    self._global_subscriptions[idx].active = False
                    
            # Recherche dans les abonnements spécifiques
            else:
                for event_type, subscriptions in self._subscriptions.items():
                    for sub in subscriptions:
                        if id(sub) == int(subscription_id.split("_")[1]):
                            sub.active = False
                            break
                            
    async def publish(self, event: BaseEvent, wait_for_processing: bool = False):
        """
        Publie un événement sur le bus
        
        Args:
            event: Événement à publier
            wait_for_processing: Attendre que l'événement soit traité
        """
        if not self._running:
            self._logger.warning("Cannot publish event: message bus not running")
            return
            
        # Applique les filtres
        if not self._apply_filters(event):
            return
            
        # Ajoute à l'historique
        self._recent_events.append((datetime.utcnow(), event))
        
        # Priorité inversée pour queue (1 = haute priorité)
        priority = 5 - event.priority.value
        
        try:
            # Ajoute à la queue avec priorité
            await self._event_queue.put((priority, time.time(), event))
            self._stats.total_published += 1
            self._stats.events_per_type[event.event_type] += 1
            self._stats.last_event_time = datetime.utcnow()
            
            if wait_for_processing:
                # Attend un court délai pour le traitement
                await asyncio.sleep(0.01)
                
        except asyncio.QueueFull:
            self._logger.error(f"Event queue full, dropping event: {event.event_type}")
            await self._handle_queue_full(event)
            
    def publish_sync(self, event: BaseEvent):
        """Version synchrone de publish (pour threads non-async)"""
        if asyncio.get_running_loop():
            # Si on est dans une boucle async, utilise create_task
            asyncio.create_task(self.publish(event))
        else:
            # Sinon crée une nouvelle boucle
            asyncio.run(self.publish(event))
            
    async def _worker_loop(self, worker_name: str):
        """Boucle principale d'un worker de traitement"""
        self._logger.info(f"Worker {worker_name} started")
        
        while self._running:
            try:
                # Récupère un événement avec timeout
                priority, timestamp, event = await asyncio.wait_for(
                    self._event_queue.get(), timeout=1.0
                )
                
                # Traite l'événement
                start_time = time.time()
                await self._process_event(event)
                processing_time = time.time() - start_time
                
                # Met à jour les statistiques
                self._stats.total_processed += 1
                self._update_avg_processing_time(processing_time)
                
                # Marque la tâche comme terminée
                self._event_queue.task_done()
                
            except asyncio.TimeoutError:
                continue  # Timeout normal, continue la boucle
            except Exception as e:
                self._logger.error(f"Worker {worker_name} error: {e}")
                self._stats.total_errors += 1
                
        self._logger.info(f"Worker {worker_name} stopped")
        
    async def _process_event(self, event: BaseEvent):
        """Traite un événement en appelant tous les callbacks appropriés"""
        callbacks_to_call = []
        
        with self._lock:
            # Récupère les abonnements globaux
            for subscription in self._global_subscriptions:
                if self._should_process_subscription(subscription, event):
                    callbacks_to_call.append(subscription)
                    
            # Récupère les abonnements spécifiques au type d'événement
            for subscription in self._subscriptions[event.event_type]:
                if self._should_process_subscription(subscription, event):
                    callbacks_to_call.append(subscription)
                    
        # Appelle les callbacks de manière asynchrone
        if callbacks_to_call:
            await asyncio.gather(
                *[self._call_callback(sub.callback, event) for sub in callbacks_to_call],
                return_exceptions=True
            )
            
    def _should_process_subscription(self, subscription: SubscriptionInfo, event: BaseEvent) -> bool:
        """Détermine si un abonnement doit traiter un événement"""
        if not subscription.active:
            return False
            
        # Vérifie le filtre de priorité
        if subscription.priority_filter and event.priority.value < subscription.priority_filter.value:
            return False
            
        # Vérifie le type d'événement pour les abonnements spécifiques
        if subscription.event_types and event.event_type not in subscription.event_types:
            return False
            
        return True
        
    async def _call_callback(self, callback: Callable[[BaseEvent], None], event: BaseEvent):
        """Appelle un callback de manière sécurisée"""
        try:
            # Détermine si le callback est async ou sync
            if asyncio.iscoroutinefunction(callback):
                await callback(event)
            else:
                # Exécute le callback sync dans le pool de threads
                loop = asyncio.get_event_loop()
                await loop.run_in_executor(self._executor, callback, event)
                
        except Exception as e:
            self._logger.error(f"Callback error for event {event.event_type}: {e}")
            await self._handle_callback_error(e, event)
            
    async def _handle_callback_error(self, error: Exception, event: BaseEvent):
        """Gère les erreurs de callback"""
        self._stats.total_errors += 1
        
        # Appelle les gestionnaires d'erreurs
        for error_handler in self._error_handlers:
            try:
                if asyncio.iscoroutinefunction(error_handler):
                    await error_handler(error, event)
                else:
                    error_handler(error, event)
            except Exception as e:
                self._logger.error(f"Error handler failed: {e}")
                
        # Publie un événement d'erreur système
        error_event = SystemErrorEvent(
            source="message_bus",
            error_type=type(error).__name__,
            error_message=str(error),
            component="callback_processor"
        )
        
        # Évite la récursion infinie
        if event.event_type != EventType.SYSTEM_ERROR:
            await self.publish(error_event)
            
    async def _handle_queue_full(self, dropped_event: BaseEvent):
        """Gère le cas où la queue est pleine"""
        # Log l'événement perdu
        self._logger.error(f"Dropped event due to full queue: {dropped_event.event_type}")
        
        # Essaie de faire de la place en traitant quelques événements de faible priorité
        processed_count = 0
        while processed_count < 10 and not self._event_queue.empty():
            try:
                priority, timestamp, event = self._event_queue.get_nowait()
                if priority > 3:  # Faible priorité
                    self._event_queue.task_done()
                    processed_count += 1
                else:
                    # Remet l'événement important
                    await self._event_queue.put((priority, timestamp, event))
                    break
            except asyncio.QueueEmpty:
                break
                
    def _apply_filters(self, event: BaseEvent) -> bool:
        """Applique les filtres d'événements"""
        for filter_func in self._event_filters:
            try:
                if not filter_func(event):
                    return False
            except Exception as e:
                self._logger.error(f"Event filter error: {e}")
                
        return True
        
    def _update_avg_processing_time(self, processing_time: float):
        """Met à jour le temps de traitement moyen"""
        if self._stats.total_processed == 1:
            self._stats.average_processing_time = processing_time
        else:
            # Moyenne mobile pondérée
            alpha = 0.1
            self._stats.average_processing_time = (
                alpha * processing_time + 
                (1 - alpha) * self._stats.average_processing_time
            )
            
    async def _stats_worker(self):
        """Worker pour les statistiques périodiques"""
        while self._running:
            try:
                await asyncio.sleep(60)  # Statistiques toutes les minutes
                
                if self._stats.total_published > 0:
                    self._logger.info(
                        f"Message Bus Stats - Published: {self._stats.total_published}, "
                        f"Processed: {self._stats.total_processed}, "
                        f"Errors: {self._stats.total_errors}, "
                        f"Avg Processing: {self._stats.average_processing_time:.4f}s, "
                        f"Queue Size: {self._event_queue.qsize()}"
                    )
                    
            except Exception as e:
                self._logger.error(f"Stats worker error: {e}")
                
    # === MÉTHODES UTILITAIRES ===
    
    def add_error_handler(self, handler: Callable[[Exception, BaseEvent], None]):
        """Ajoute un gestionnaire d'erreurs personnalisé"""
        self._error_handlers.append(handler)
        
    def add_event_filter(self, filter_func: Callable[[BaseEvent], bool]):
        """Ajoute un filtre d'événements"""
        self._event_filters.append(filter_func)
        
    def get_stats(self) -> EventStats:
        """Retourne les statistiques actuelles"""
        return self._stats
        
    def get_recent_events(self, count: int = 100) -> List[tuple]:
        """Retourne les événements récents pour debug"""
        return list(self._recent_events)[-count:]
        
    def get_queue_size(self) -> int:
        """Retourne la taille actuelle de la queue"""
        return self._event_queue.qsize()
        
    def get_subscription_count(self) -> Dict[str, int]:
        """Retourne le nombre d'abonnements par type"""
        with self._lock:
            counts = {}
            for event_type, subs in self._subscriptions.items():
                counts[event_type.value] = len([s for s in subs if s.active])
            counts["global"] = len([s for s in self._global_subscriptions if s.active])
            return counts
            
    def is_running(self) -> bool:
        """Vérifie si le bus est en cours d'exécution"""
        return self._running
        
    async def wait_for_empty_queue(self, timeout: float = 30.0):
        """Attend que la queue soit vide"""
        start_time = time.time()
        while self._event_queue.qsize() > 0 and (time.time() - start_time) < timeout:
            await asyncio.sleep(0.1)
            
    def cleanup_inactive_subscriptions(self):
        """Nettoie les abonnements inactifs"""
        with self._lock:
            # Nettoie les abonnements globaux
            self._global_subscriptions = [s for s in self._global_subscriptions if s.active]
            
            # Nettoie les abonnements spécifiques
            for event_type in list(self._subscriptions.keys()):
                active_subs = [s for s in self._subscriptions[event_type] if s.active]
                if active_subs:
                    self._subscriptions[event_type] = active_subs
                else:
                    del self._subscriptions[event_type]


# Instance globale du message bus
message_bus = MessageBus()

# Fonctions utilitaires pour faciliter l'utilisation
async def publish_event(event: BaseEvent, wait_for_processing: bool = False):
    """Fonction utilitaire pour publier un événement"""
    await message_bus.publish(event, wait_for_processing)

def publish_event_sync(event: BaseEvent):
    """Fonction utilitaire pour publier un événement en mode synchrone"""
    message_bus.publish_sync(event)

def subscribe_to_events(
    callback: Callable[[BaseEvent], None],
    event_types: Optional[List[EventType]] = None,
    priority_filter: Optional[Priority] = None,
    subscriber_name: str = "unknown"
) -> str:
    """Fonction utilitaire pour s'abonner à des événements"""
    return message_bus.subscribe(callback, event_types, priority_filter, subscriber_name)
