"""
Collecteur de données historiques
Récupère et stocke les données OHLCV depuis les exchanges
"""

import asyncio
import ccxt
import pandas as pd
import csv
from typing import Dict, List, Optional, Tuple, Any
from datetime import datetime, timedelta
from pathlib import Path
import time
from decimal import Decimal
import os

from .data_structures import Candle, CandleStatus, market_data_cache
from ..config.settings import GENERAL_CONFIG, TRADING_CONFIG
from ..config.exchanges_config import EXCHANGES_MANAGER
from ..utils.logger import get_logger


class HistoricalDataCollector:
    """
    Collecteur de données historiques depuis les exchanges
    Stockage optimisé en CSV avec rotation automatique
    """
    
    def __init__(self):
        self.logger = get_logger(__name__)
        
        # Configuration
        self._config = GENERAL_CONFIG
        self._trading_config = TRADING_CONFIG
        self._exchanges_config = EXCHANGES_MANAGER
        
        # Exchanges connectés
        self._exchanges: Dict[str, ccxt.Exchange] = {}
        
        # Répertoire de données
        self._data_dir = Path(self._config.DATA_DIR or "data")
        self._data_dir.mkdir(exist_ok=True)
        
        # Paramètres de collecte
        self._target_pairs = self._config.TARGET_PAIRS
        self._timeframes = self._config.TIMEFRAMES
        
        # État de la collecte
        self._collecting = False
        self._collect_tasks: List[asyncio.Task] = []
        
        # Statistiques
        self._stats = {
            "total_candles_collected": 0,
            "total_api_calls": 0,
            "errors": 0,
            "last_collection_time": None,
            "collections_per_exchange": {}
        }
        
        # Rate limiting
        self._rate_limits: Dict[str, Dict[str, float]] = {}
        
    async def start(self):
        """Démarre le collecteur"""
        if self._collecting:
            self.logger.warning("Historical data collector already running")
            return
            
        self.logger.info("Starting historical data collector...")
        
        try:
            # Initialise les exchanges
            await self._initialize_exchanges()
            
            # Crée les répertoires nécessaires
            await self._setup_data_directories()
            
            self._collecting = True
            self.logger.info("Historical data collector started")
            
        except Exception as e:
            self.logger.error(f"Failed to start historical data collector: {e}")
            raise
            
    async def stop(self):
        """Arrête le collecteur"""
        if not self._collecting:
            return
            
        self.logger.info("Stopping historical data collector...")
        
        self._collecting = False
        
        # Annule les tâches en cours
        for task in self._collect_tasks:
            task.cancel()
            
        # Attend la fin des tâches
        if self._collect_tasks:
            await asyncio.gather(*self._collect_tasks, return_exceptions=True)
            
        self._collect_tasks.clear()
        
        # Ferme les connexions exchanges
        for exchange in self._exchanges.values():
            if hasattr(exchange, 'close'):
                await exchange.close()
                
        self.logger.info("Historical data collector stopped")
        
    async def _initialize_exchanges(self):
        """Initialise les connexions aux exchanges"""
        for exchange_name in self._config.SUPPORTED_EXCHANGES:
            try:
                config = self._exchanges_config.get_config(exchange_name)
                
                # Vérifie les credentials
                if not self._exchanges_config.validate_credentials(exchange_name):
                    self.logger.warning(f"No valid credentials for {exchange_name}, skipping")
                    continue
                    
                # Crée l'instance CCXT
                exchange_class = getattr(ccxt, exchange_name)
                
                exchange_params = {
                    'apiKey': config.api_key,
                    'secret': config.api_secret,
                    'timeout': 30000,
                    'enableRateLimit': True,
                    'sandbox': config.sandbox
                }
                
                # Paramètres spécifiques
                if hasattr(config, 'api_passphrase') and config.api_passphrase:
                    exchange_params['password'] = config.api_passphrase
                    
                exchange = exchange_class(exchange_params)
                
                # Test de connexion
                await self._test_exchange_connection(exchange, exchange_name)
                
                self._exchanges[exchange_name] = exchange
                
                # Initialise les rate limits
                self._rate_limits[exchange_name] = {
                    'last_request': 0,
                    'requests_count': 0,
                    'requests_per_minute': config.rate_limit_per_minute
                }
                
                # Initialise les stats
                self._stats["collections_per_exchange"][exchange_name] = {
                    "candles": 0,
                    "api_calls": 0,
                    "errors": 0
                }
                
                self.logger.info(f"Exchange {exchange_name} initialized successfully")
                
            except Exception as e:
                self.logger.error(f"Failed to initialize exchange {exchange_name}: {e}")
                
    async def _test_exchange_connection(self, exchange: ccxt.Exchange, exchange_name: str):
        """Test la connexion à un exchange"""
        try:
            # Test simple avec fetchMarkets
            markets = await exchange.load_markets()
            if not markets:
                raise Exception("No markets returned")
                
            self.logger.info(f"Exchange {exchange_name} connection test successful")
            
        except Exception as e:
            self.logger.error(f"Exchange {exchange_name} connection test failed: {e}")
            raise
            
    async def _setup_data_directories(self):
        """Crée la structure de répertoires pour les données"""
        for exchange_name in self._exchanges.keys():
            exchange_dir = self._data_dir / exchange_name
            exchange_dir.mkdir(exist_ok=True)
            
            for timeframe in self._timeframes:
                timeframe_dir = exchange_dir / timeframe
                timeframe_dir.mkdir(exist_ok=True)
                
    async def collect_historical_data(
        self,
        symbol: str,
        timeframe: str,
        start_date: datetime,
        end_date: Optional[datetime] = None,
        exchange_name: str = None
    ) -> bool:
        """
        Collecte des données historiques pour un symbole
        
        Args:
            symbol: Paire à collecter (ex: "BTC/USDT")
            timeframe: Timeframe (ex: "5m")
            start_date: Date de début
            end_date: Date de fin (None = maintenant)
            exchange_name: Exchange spécifique (None = tous)
            
        Returns:
            True si succès, False sinon
        """
        if end_date is None:
            end_date = datetime.utcnow()
            
        exchanges_to_use = [exchange_name] if exchange_name else list(self._exchanges.keys())
        
        success = True
        
        for exch_name in exchanges_to_use:
            if exch_name not in self._exchanges:
                self.logger.warning(f"Exchange {exch_name} not available")
                continue
                
            try:
                await self._collect_symbol_data(
                    exch_name, symbol, timeframe, start_date, end_date
                )
            except Exception as e:
                self.logger.error(f"Error collecting {symbol} from {exch_name}: {e}")
                success = False
                
        return success
        
    async def _collect_symbol_data(
        self,
        exchange_name: str,
        symbol: str,
        timeframe: str,
        start_date: datetime,
        end_date: datetime
    ):
        """Collecte les données pour un symbole sur un exchange"""
        exchange = self._exchanges[exchange_name]
        
        self.logger.info(
            f"Collecting {symbol} {timeframe} from {exchange_name} "
            f"({start_date.date()} to {end_date.date()})"
        )
        
        # Prépare le fichier CSV
        csv_path = self._get_csv_path(exchange_name, symbol, timeframe)
        
        # Charge les données existantes pour éviter les doublons
        existing_timestamps = await self._load_existing_timestamps(csv_path)
        
        # Calcule les intervalles à récupérer
        current_time = start_date
        all_candles = []
        
        while current_time < end_date:
            # Respect du rate limit
            await self._respect_rate_limit(exchange_name)
            
            try:
                # Calcule la fin de la fenêtre (max 1000 bougies par call)
                window_end = min(
                    current_time + self._get_timeframe_delta(timeframe) * 1000,
                    end_date
                )
                
                # Appel API
                ohlcv_data = await exchange.fetch_ohlcv(
                    symbol,
                    timeframe,
                    int(current_time.timestamp() * 1000),
                    limit=1000
                )
                
                self._stats["total_api_calls"] += 1
                self._stats["collections_per_exchange"][exchange_name]["api_calls"] += 1
                
                if not ohlcv_data:
                    break
                    
                # Convertit en objets Candle
                candles = []
                for ohlcv in ohlcv_data:
                    timestamp = datetime.fromtimestamp(ohlcv[0] / 1000)
                    
                    # Évite les doublons
                    if timestamp.timestamp() in existing_timestamps:
                        continue
                        
                    candle = Candle(
                        symbol=symbol,
                        timeframe=timeframe,
                        open_time=timestamp,
                        close_time=timestamp + self._get_timeframe_delta(timeframe),
                        open_price=Decimal(str(ohlcv[1])),
                        high_price=Decimal(str(ohlcv[2])),
                        low_price=Decimal(str(ohlcv[3])),
                        close_price=Decimal(str(ohlcv[4])),
                        volume=Decimal(str(ohlcv[5])),
                        exchange=exchange_name,
                        status=CandleStatus.CLOSED
                    )
                    
                    candles.append(candle)
                    
                all_candles.extend(candles)
                
                # Sauvegarde périodique
                if len(all_candles) >= 5000:
                    await self._save_candles_to_csv(csv_path, all_candles)
                    
                    self._stats["total_candles_collected"] += len(all_candles)
                    self._stats["collections_per_exchange"][exchange_name]["candles"] += len(all_candles)
                    
                    all_candles = []
                    
                # Avance dans le temps
                if ohlcv_data:
                    last_timestamp = datetime.fromtimestamp(ohlcv_data[-1][0] / 1000)
                    current_time = last_timestamp + self._get_timeframe_delta(timeframe)
                else:
                    break
                    
                # Petite pause pour éviter la surcharge
                await asyncio.sleep(0.1)
                
            except Exception as e:
                self.logger.error(f"Error fetching data for {symbol}: {e}")
                self._stats["errors"] += 1
                self._stats["collections_per_exchange"][exchange_name]["errors"] += 1
                
                # Pause plus longue en cas d'erreur
                await asyncio.sleep(1.0)
                
        # Sauvegarde finale
        if all_candles:
            await self._save_candles_to_csv(csv_path, all_candles)
            
            self._stats["total_candles_collected"] += len(all_candles)
            self._stats["collections_per_exchange"][exchange_name]["candles"] += len(all_candles)
            
        self._stats["last_collection_time"] = datetime.utcnow()
        
        self.logger.info(
            f"Collected {len(all_candles)} candles for {symbol} {timeframe} from {exchange_name}"
        )
        
    def _get_csv_path(self, exchange_name: str, symbol: str, timeframe: str) -> Path:
        """Génère le chemin du fichier CSV"""
        # Normalise le nom du symbole pour le filesystem
        safe_symbol = symbol.replace('/', '_').replace('-', '_')
        
        filename = f"{safe_symbol}_{timeframe}.csv"
        return self._data_dir / exchange_name / timeframe / filename
        
    async def _load_existing_timestamps(self, csv_path: Path) -> set:
        """Charge les timestamps existants pour éviter les doublons"""
        existing_timestamps = set()
        
        if csv_path.exists():
            try:
                df = pd.read_csv(csv_path)
                if 'timestamp' in df.columns:
                    timestamps = pd.to_datetime(df['timestamp'])
                    existing_timestamps = set(ts.timestamp() for ts in timestamps)
            except Exception as e:
                self.logger.warning(f"Error loading existing data from {csv_path}: {e}")
                
        return existing_timestamps
        
    async def _save_candles_to_csv(self, csv_path: Path, candles: List[Candle]):
        """Sauvegarde les bougies en CSV"""
        try:
            # Prépare les données
            data = []
            for candle in candles:
                data.append({
                    'timestamp': candle.open_time.isoformat(),
                    'open': float(candle.open_price),
                    'high': float(candle.high_price),
                    'low': float(candle.low_price),
                    'close': float(candle.close_price),
                    'volume': float(candle.volume),
                    'symbol': candle.symbol,
                    'timeframe': candle.timeframe,
                    'exchange': candle.exchange
                })
                
            # Crée le DataFrame
            df = pd.DataFrame(data)
            
            # Sauvegarde (append si le fichier existe)
            if csv_path.exists():
                # Charge les données existantes
                existing_df = pd.read_csv(csv_path)
                
                # Combine et supprime les doublons
                combined_df = pd.concat([existing_df, df], ignore_index=True)
                combined_df = combined_df.drop_duplicates(subset=['timestamp'], keep='last')
                
                # Trie par timestamp
                combined_df['timestamp'] = pd.to_datetime(combined_df['timestamp'])
                combined_df = combined_df.sort_values('timestamp')
                
                combined_df.to_csv(csv_path, index=False)
            else:
                # Premier fichier
                df['timestamp'] = pd.to_datetime(df['timestamp'])
                df = df.sort_values('timestamp')
                df.to_csv(csv_path, index=False)
                
            # Ajoute au cache si configuré
            for candle in candles:
                market_data_cache.add_candle(candle)
                
        except Exception as e:
            self.logger.error(f"Error saving candles to CSV {csv_path}: {e}")
            raise
            
    def _get_timeframe_delta(self, timeframe: str) -> timedelta:
        """Convertit un timeframe en timedelta"""
        timeframe_map = {
            "1s": timedelta(seconds=1),
            "1m": timedelta(minutes=1),
            "5m": timedelta(minutes=5),
            "15m": timedelta(minutes=15),
            "1h": timedelta(hours=1),
            "4h": timedelta(hours=4),
            "1d": timedelta(days=1)
        }
        
        return timeframe_map.get(timeframe, timedelta(minutes=5))
        
    async def _respect_rate_limit(self, exchange_name: str):
        """Respecte les limites de taux d'API"""
        if exchange_name not in self._rate_limits:
            return
            
        rate_info = self._rate_limits[exchange_name]
        current_time = time.time()
        
        # Calcule le délai nécessaire
        time_since_last = current_time - rate_info['last_request']
        min_interval = 60.0 / rate_info['requests_per_minute']  # secondes entre requêtes
        
        if time_since_last < min_interval:
            sleep_time = min_interval - time_since_last
            await asyncio.sleep(sleep_time)
            
        rate_info['last_request'] = time.time()
        rate_info['requests_count'] += 1
        
    async def collect_recent_data(
        self,
        days_back: int = 30,
        symbols: Optional[List[str]] = None,
        timeframes: Optional[List[str]] = None
    ) -> bool:
        """
        Collecte les données récentes pour tous les symboles configurés
        
        Args:
            days_back: Nombre de jours à récupérer
            symbols: Symboles spécifiques (None = tous configurés)
            timeframes: Timeframes spécifiques (None = tous configurés)
            
        Returns:
            True si succès global
        """
        if not self._collecting:
            await self.start()
            
        symbols_to_collect = symbols or self._target_pairs
        timeframes_to_collect = timeframes or self._timeframes
        
        start_date = datetime.utcnow() - timedelta(days=days_back)
        
        self.logger.info(
            f"Starting bulk collection: {len(symbols_to_collect)} symbols, "
            f"{len(timeframes_to_collect)} timeframes, {days_back} days back"
        )
        
        success_count = 0
        total_count = 0
        
        for symbol in symbols_to_collect:
            for timeframe in timeframes_to_collect:
                total_count += 1
                
                try:
                    success = await self.collect_historical_data(
                        symbol, timeframe, start_date
                    )
                    
                    if success:
                        success_count += 1
                        
                except Exception as e:
                    self.logger.error(f"Error collecting {symbol} {timeframe}: {e}")
                    
        success_rate = success_count / total_count if total_count > 0 else 0
        
        self.logger.info(
            f"Bulk collection completed: {success_count}/{total_count} successful "
            f"({success_rate:.1%})"
        )
        
        return success_rate > 0.8  # Considère comme succès si >80%
        
    async def update_all_data(self):
        """Met à jour toutes les données existantes"""
        self.logger.info("Starting data update for all existing files...")
        
        updated_count = 0
        
        # Parcourt tous les fichiers CSV existants
        for exchange_dir in self._data_dir.iterdir():
            if not exchange_dir.is_dir():
                continue
                
            exchange_name = exchange_dir.name
            
            if exchange_name not in self._exchanges:
                continue
                
            for timeframe_dir in exchange_dir.iterdir():
                if not timeframe_dir.is_dir():
                    continue
                    
                timeframe = timeframe_dir.name
                
                for csv_file in timeframe_dir.glob("*.csv"):
                    try:
                        # Extrait le symbole du nom de fichier
                        symbol_part = csv_file.stem.replace(f"_{timeframe}", "")
                        symbol = symbol_part.replace("_", "/")
                        
                        # Trouve la dernière date dans le fichier
                        df = pd.read_csv(csv_file)
                        if df.empty:
                            continue
                            
                        df['timestamp'] = pd.to_datetime(df['timestamp'])
                        last_date = df['timestamp'].max()
                        
                        # Met à jour depuis la dernière date
                        await self.collect_historical_data(
                            symbol, timeframe, last_date, None, exchange_name
                        )
                        
                        updated_count += 1
                        
                    except Exception as e:
                        self.logger.error(f"Error updating {csv_file}: {e}")
                        
        self.logger.info(f"Data update completed: {updated_count} files updated")
        
    def get_available_data(self) -> Dict[str, Any]:
        """Retourne un résumé des données disponibles"""
        summary = {
            "exchanges": {},
            "total_files": 0,
            "total_size_mb": 0
        }
        
        for exchange_dir in self._data_dir.iterdir():
            if not exchange_dir.is_dir():
                continue
                
            exchange_name = exchange_dir.name
            exchange_info = {
                "timeframes": {},
                "files_count": 0,
                "size_mb": 0
            }
            
            for timeframe_dir in exchange_dir.iterdir():
                if not timeframe_dir.is_dir():
                    continue
                    
                timeframe = timeframe_dir.name
                timeframe_info = {
                    "symbols": [],
                    "files_count": 0,
                    "size_mb": 0
                }
                
                for csv_file in timeframe_dir.glob("*.csv"):
                    # Extrait le symbole
                    symbol_part = csv_file.stem.replace(f"_{timeframe}", "")
                    symbol = symbol_part.replace("_", "/")
                    
                    timeframe_info["symbols"].append(symbol)
                    timeframe_info["files_count"] += 1
                    
                    # Taille du fichier
                    size_mb = csv_file.stat().st_size / (1024 * 1024)
                    timeframe_info["size_mb"] += size_mb
                    
                exchange_info["timeframes"][timeframe] = timeframe_info
                exchange_info["files_count"] += timeframe_info["files_count"]
                exchange_info["size_mb"] += timeframe_info["size_mb"]
                
            summary["exchanges"][exchange_name] = exchange_info
            summary["total_files"] += exchange_info["files_count"]
            summary["total_size_mb"] += exchange_info["size_mb"]
            
        return summary
        
    def get_stats(self) -> Dict[str, Any]:
        """Retourne les statistiques de collecte"""
        stats = self._stats.copy()
        stats["available_data"] = self.get_available_data()
        stats["active_exchanges"] = list(self._exchanges.keys())
        stats["is_collecting"] = self._collecting
        
        return stats
        
    async def load_data_to_cache(
        self,
        symbol: str,
        timeframe: str,
        exchange: str = None,
        days_back: int = 30
    ) -> bool:
        """Charge des données depuis CSV vers le cache"""
        try:
            if exchange is None:
                exchange = list(self._exchanges.keys())[0] if self._exchanges else "binance"
                
            csv_path = self._get_csv_path(exchange, symbol, timeframe)
            
            if not csv_path.exists():
                self.logger.warning(f"No data file found: {csv_path}")
                return False
                
            # Charge le CSV
            df = pd.read_csv(csv_path)
            df['timestamp'] = pd.to_datetime(df['timestamp'])
            
            # Filtre par date si nécessaire
            if days_back > 0:
                cutoff_date = datetime.utcnow() - timedelta(days=days_back)
                df = df[df['timestamp'] >= cutoff_date]
                
            # Convertit en objets Candle et ajoute au cache
            for _, row in df.iterrows():
                candle = Candle(
                    symbol=symbol,
                    timeframe=timeframe,
                    open_time=row['timestamp'],
                    close_time=row['timestamp'] + self._get_timeframe_delta(timeframe),
                    open_price=Decimal(str(row['open'])),
                    high_price=Decimal(str(row['high'])),
                    low_price=Decimal(str(row['low'])),
                    close_price=Decimal(str(row['close'])),
                    volume=Decimal(str(row['volume'])),
                    exchange=exchange,
                    status=CandleStatus.CLOSED
                )
                
                market_data_cache.add_candle(candle)
                
            self.logger.info(f"Loaded {len(df)} candles for {symbol} {timeframe} to cache")
            return True
            
        except Exception as e:
            self.logger.error(f"Error loading data to cache: {e}")
            return False
