"""
Structures de données pour bougies, ticks et données de marché
Classes optimisées pour le trading haute fréquence
"""

from dataclasses import dataclass, field
from typing import Optional, List, Dict, Any, Union
from decimal import Decimal, ROUND_HALF_UP
from datetime import datetime, timezone
from enum import Enum
import pandas as pd
import numpy as np


class TickType(Enum):
    """Types de ticks"""
    TRADE = "trade"
    BID = "bid" 
    ASK = "ask"
    QUOTE = "quote"


class CandleStatus(Enum):
    """Statut d'une bougie"""
    OPEN = "open"      # Bougie en cours de formation
    CLOSED = "closed"  # Bougie fermée
    PARTIAL = "partial" # Bougie partielle (données incomplètes)


@dataclass
class Tick:
    """
    Tick de données de marché
    Représente un point de données en temps réel
    """
    symbol: str
    timestamp: datetime
    price: Decimal
    volume: Decimal = Decimal("0")
    tick_type: TickType = TickType.TRADE
    
    # Pour les quotes bid/ask
    bid: Optional[Decimal] = None
    ask: Optional[Decimal] = None
    bid_size: Optional[Decimal] = None
    ask_size: Optional[Decimal] = None
    
    # Métadonnées
    exchange: str = ""
    trade_id: Optional[str] = None
    sequence: Optional[int] = None
    
    def __post_init__(self):
        """Validation et normalisation"""
        # Assure que le timestamp a une timezone
        if self.timestamp.tzinfo is None:
            self.timestamp = self.timestamp.replace(tzinfo=timezone.utc)
            
        # Arrondit les prix pour éviter les problèmes de précision
        self.price = self.price.quantize(Decimal('0.00000001'), rounding=ROUND_HALF_UP)
        
        if self.volume:
            self.volume = self.volume.quantize(Decimal('0.00000001'), rounding=ROUND_HALF_UP)
            
        if self.bid:
            self.bid = self.bid.quantize(Decimal('0.00000001'), rounding=ROUND_HALF_UP)
        if self.ask:
            self.ask = self.ask.quantize(Decimal('0.00000001'), rounding=ROUND_HALF_UP)
            
    @property
    def spread(self) -> Optional[Decimal]:
        """Calcule le spread bid-ask"""
        if self.bid and self.ask:
            return self.ask - self.bid
        return None
        
    @property
    def mid_price(self) -> Optional[Decimal]:
        """Calcule le prix moyen bid-ask"""
        if self.bid and self.ask:
            return (self.bid + self.ask) / 2
        return None
        
    def to_dict(self) -> Dict[str, Any]:
        """Convertit en dictionnaire"""
        return {
            "symbol": self.symbol,
            "timestamp": self.timestamp.isoformat(),
            "price": float(self.price),
            "volume": float(self.volume),
            "tick_type": self.tick_type.value,
            "bid": float(self.bid) if self.bid else None,
            "ask": float(self.ask) if self.ask else None,
            "bid_size": float(self.bid_size) if self.bid_size else None,
            "ask_size": float(self.ask_size) if self.ask_size else None,
            "exchange": self.exchange,
            "trade_id": self.trade_id,
            "sequence": self.sequence,
            "spread": float(self.spread) if self.spread else None,
            "mid_price": float(self.mid_price) if self.mid_price else None
        }


@dataclass
class Candle:
    """
    Bougie OHLCV
    Structure principale pour l'analyse technique
    """
    symbol: str
    timeframe: str  # "1m", "5m", "1h", etc.
    open_time: datetime
    close_time: datetime
    
    # Prix OHLC
    open_price: Decimal
    high_price: Decimal
    low_price: Decimal
    close_price: Decimal
    
    # Volume
    volume: Decimal
    quote_volume: Optional[Decimal] = None  # Volume en quote asset
    
    # Statistiques trades
    trades_count: Optional[int] = None
    taker_buy_volume: Optional[Decimal] = None
    taker_buy_quote_volume: Optional[Decimal] = None
    
    # Métadonnées
    exchange: str = ""
    status: CandleStatus = CandleStatus.CLOSED
    
    def __post_init__(self):
        """Validation et normalisation"""
        # Assure timezone UTC
        if self.open_time.tzinfo is None:
            self.open_time = self.open_time.replace(tzinfo=timezone.utc)
        if self.close_time.tzinfo is None:
            self.close_time = self.close_time.replace(tzinfo=timezone.utc)
            
        # Arrondit les prix
        precision = Decimal('0.00000001')
        self.open_price = self.open_price.quantize(precision, rounding=ROUND_HALF_UP)
        self.high_price = self.high_price.quantize(precision, rounding=ROUND_HALF_UP)
        self.low_price = self.low_price.quantize(precision, rounding=ROUND_HALF_UP)
        self.close_price = self.close_price.quantize(precision, rounding=ROUND_HALF_UP)
        self.volume = self.volume.quantize(precision, rounding=ROUND_HALF_UP)
        
        if self.quote_volume:
            self.quote_volume = self.quote_volume.quantize(precision, rounding=ROUND_HALF_UP)
            
        # Validation logique des prix
        self._validate_prices()
        
    def _validate_prices(self):
        """Valide la cohérence des prix OHLC"""
        if self.high_price < max(self.open_price, self.close_price):
            self.high_price = max(self.open_price, self.close_price, self.high_price)
            
        if self.low_price > min(self.open_price, self.close_price):
            self.low_price = min(self.open_price, self.close_price, self.low_price)
            
    @property
    def duration_minutes(self) -> float:
        """Durée de la bougie en minutes"""
        return (self.close_time - self.open_time).total_seconds() / 60
        
    @property
    def price_change(self) -> Decimal:
        """Changement de prix (close - open)"""
        return self.close_price - self.open_price
        
    @property
    def price_change_percent(self) -> float:
        """Changement de prix en pourcentage"""
        if self.open_price == 0:
            return 0.0
        return float((self.price_change / self.open_price) * 100)
        
    @property
    def body_size(self) -> Decimal:
        """Taille du corps de la bougie"""
        return abs(self.close_price - self.open_price)
        
    @property
    def upper_shadow(self) -> Decimal:
        """Taille de la mèche haute"""
        return self.high_price - max(self.open_price, self.close_price)
        
    @property
    def lower_shadow(self) -> Decimal:
        """Taille de la mèche basse"""
        return min(self.open_price, self.close_price) - self.low_price
        
    @property
    def range_size(self) -> Decimal:
        """Range total (high - low)"""
        return self.high_price - self.low_price
        
    @property
    def is_bullish(self) -> bool:
        """Bougie haussière"""
        return self.close_price > self.open_price
        
    @property
    def is_bearish(self) -> bool:
        """Bougie baissière"""
        return self.close_price < self.open_price
        
    @property
    def is_doji(self, threshold: float = 0.1) -> bool:
        """Bougie doji (corps petit)"""
        if self.range_size == 0:
            return True
        body_ratio = float(self.body_size / self.range_size)
        return body_ratio <= threshold / 100
        
    def typical_price(self) -> Decimal:
        """Prix typique (HLC/3)"""
        return (self.high_price + self.low_price + self.close_price) / 3
        
    def median_price(self) -> Decimal:
        """Prix médian (HL/2)"""
        return (self.high_price + self.low_price) / 2
        
    def weighted_close(self) -> Decimal:
        """Prix pondéré (OHLC/4)"""
        return (self.open_price + self.high_price + self.low_price + self.close_price) / 4
        
    def update_with_tick(self, tick: Tick):
        """Met à jour la bougie avec un nouveau tick"""
        if self.status == CandleStatus.CLOSED:
            return  # Ne peut pas modifier une bougie fermée
            
        # Met à jour les prix
        if tick.price > self.high_price:
            self.high_price = tick.price
        if tick.price < self.low_price:
            self.low_price = tick.price
            
        self.close_price = tick.price
        self.volume += tick.volume
        
        # Met à jour le timestamp de fermeture
        self.close_time = tick.timestamp
        
    def to_dict(self) -> Dict[str, Any]:
        """Convertit en dictionnaire"""
        return {
            "symbol": self.symbol,
            "timeframe": self.timeframe,
            "open_time": self.open_time.isoformat(),
            "close_time": self.close_time.isoformat(),
            "open": float(self.open_price),
            "high": float(self.high_price),
            "low": float(self.low_price),
            "close": float(self.close_price),
            "volume": float(self.volume),
            "quote_volume": float(self.quote_volume) if self.quote_volume else None,
            "trades_count": self.trades_count,
            "taker_buy_volume": float(self.taker_buy_volume) if self.taker_buy_volume else None,
            "taker_buy_quote_volume": float(self.taker_buy_quote_volume) if self.taker_buy_quote_volume else None,
            "exchange": self.exchange,
            "status": self.status.value,
            "price_change": float(self.price_change),
            "price_change_percent": self.price_change_percent,
            "body_size": float(self.body_size),
            "range_size": float(self.range_size),
            "is_bullish": self.is_bullish,
            "is_bearish": self.is_bearish,
            "is_doji": self.is_doji()
        }
        
    def to_pandas_row(self) -> Dict[str, Any]:
        """Convertit en ligne pandas avec colonnes standard"""
        return {
            "timestamp": self.open_time,
            "open": float(self.open_price),
            "high": float(self.high_price),
            "low": float(self.low_price),
            "close": float(self.close_price),
            "volume": float(self.volume)
        }


@dataclass
class OrderBookLevel:
    """Niveau du carnet d'ordres"""
    price: Decimal
    quantity: Decimal
    orders_count: Optional[int] = None
    
    def __post_init__(self):
        precision = Decimal('0.00000001')
        self.price = self.price.quantize(precision, rounding=ROUND_HALF_UP)
        self.quantity = self.quantity.quantize(precision, rounding=ROUND_HALF_UP)
        
    @property
    def value(self) -> Decimal:
        """Valeur en quote asset"""
        return self.price * self.quantity


@dataclass
class OrderBook:
    """
    Carnet d'ordres complet
    """
    symbol: str
    timestamp: datetime
    bids: List[OrderBookLevel] = field(default_factory=list)
    asks: List[OrderBookLevel] = field(default_factory=list)
    exchange: str = ""
    
    def __post_init__(self):
        if self.timestamp.tzinfo is None:
            self.timestamp = self.timestamp.replace(tzinfo=timezone.utc)
            
        # Trie les ordres (bids décroissants, asks croissants)
        self.bids.sort(key=lambda x: x.price, reverse=True)
        self.asks.sort(key=lambda x: x.price)
        
    @property
    def best_bid(self) -> Optional[Decimal]:
        """Meilleure offre d'achat"""
        return self.bids[0].price if self.bids else None
        
    @property
    def best_ask(self) -> Optional[Decimal]:
        """Meilleure offre de vente"""
        return self.asks[0].price if self.asks else None
        
    @property
    def spread(self) -> Optional[Decimal]:
        """Spread bid-ask"""
        if self.best_bid and self.best_ask:
            return self.best_ask - self.best_bid
        return None
        
    @property
    def spread_percent(self) -> Optional[float]:
        """Spread en pourcentage"""
        if self.spread and self.best_bid:
            return float((self.spread / self.best_bid) * 100)
        return None
        
    @property
    def mid_price(self) -> Optional[Decimal]:
        """Prix moyen"""
        if self.best_bid and self.best_ask:
            return (self.best_bid + self.best_ask) / 2
        return None
        
    def get_depth(self, side: str, depth_levels: int = 10) -> List[OrderBookLevel]:
        """Récupère la profondeur du carnet"""
        if side.lower() == "bid":
            return self.bids[:depth_levels]
        elif side.lower() == "ask":
            return self.asks[:depth_levels]
        else:
            raise ValueError("side must be 'bid' or 'ask'")
            
    def get_volume_at_price(self, price: Decimal, side: str) -> Decimal:
        """Volume disponible à un prix donné"""
        levels = self.bids if side.lower() == "bid" else self.asks
        
        for level in levels:
            if level.price == price:
                return level.quantity
        return Decimal("0")
        
    def get_volume_until_price(self, price: Decimal, side: str) -> Decimal:
        """Volume cumulé jusqu'à un prix"""
        levels = self.bids if side.lower() == "bid" else self.asks
        total_volume = Decimal("0")
        
        for level in levels:
            if side.lower() == "bid" and level.price >= price:
                total_volume += level.quantity
            elif side.lower() == "ask" and level.price <= price:
                total_volume += level.quantity
            else:
                break
                
        return total_volume
        
    def get_weighted_price(self, volume: Decimal, side: str) -> Optional[Decimal]:
        """Prix moyen pondéré pour un volume donné"""
        levels = self.asks if side.lower() == "buy" else self.bids
        
        remaining_volume = volume
        total_cost = Decimal("0")
        
        for level in levels:
            if remaining_volume <= 0:
                break
                
            volume_at_level = min(remaining_volume, level.quantity)
            total_cost += volume_at_level * level.price
            remaining_volume -= volume_at_level
            
        if remaining_volume > 0:
            return None  # Volume insuffisant
            
        return total_cost / volume
        
    def to_dict(self) -> Dict[str, Any]:
        """Convertit en dictionnaire"""
        return {
            "symbol": self.symbol,
            "timestamp": self.timestamp.isoformat(),
            "bids": [(float(level.price), float(level.quantity)) for level in self.bids],
            "asks": [(float(level.price), float(level.quantity)) for level in self.asks],
            "exchange": self.exchange,
            "best_bid": float(self.best_bid) if self.best_bid else None,
            "best_ask": float(self.best_ask) if self.best_ask else None,
            "spread": float(self.spread) if self.spread else None,
            "spread_percent": self.spread_percent,
            "mid_price": float(self.mid_price) if self.mid_price else None
        }


class CandleBuffer:
    """
    Buffer circulaire pour stocker les bougies
    Optimisé pour l'accès rapide aux données récentes
    """
    
    def __init__(self, symbol: str, max_size: int = 1000):
        self.symbol = symbol
        self.max_size = max_size
        self._candles: List[Candle] = []
        self._index = 0
        
    def add_candle(self, candle: Candle):
        """Ajoute une bougie au buffer"""
        if len(self._candles) < self.max_size:
            self._candles.append(candle)
        else:
            self._candles[self._index] = candle
            self._index = (self._index + 1) % self.max_size
            
    def get_latest(self, count: int = 1) -> List[Candle]:
        """Récupère les dernières bougies"""
        if not self._candles:
            return []
            
        if len(self._candles) < self.max_size:
            # Buffer pas encore plein
            return self._candles[-count:] if count <= len(self._candles) else self._candles
        else:
            # Buffer circulaire plein
            if count >= self.max_size:
                return self._candles[self._index:] + self._candles[:self._index]
            else:
                start_idx = (self._index - count) % self.max_size
                if start_idx < self._index:
                    return self._candles[start_idx:self._index]
                else:
                    return self._candles[start_idx:] + self._candles[:self._index]
                    
    def get_all(self) -> List[Candle]:
        """Récupère toutes les bougies dans l'ordre chronologique"""
        if len(self._candles) < self.max_size:
            return self._candles.copy()
        else:
            return self._candles[self._index:] + self._candles[:self._index]
            
    def to_pandas(self) -> pd.DataFrame:
        """Convertit en DataFrame pandas"""
        candles = self.get_all()
        if not candles:
            return pd.DataFrame()
            
        data = [candle.to_pandas_row() for candle in candles]
        df = pd.DataFrame(data)
        
        if not df.empty:
            df.set_index('timestamp', inplace=True)
            df.sort_index(inplace=True)
            
        return df
        
    def clear(self):
        """Vide le buffer"""
        self._candles.clear()
        self._index = 0
        
    def __len__(self) -> int:
        return len(self._candles)
        
    def __bool__(self) -> bool:
        return bool(self._candles)


class MarketDataCache:
    """
    Cache pour données de marché multi-timeframes
    Optimisé pour accès rapide et gestion mémoire
    """
    
    def __init__(self, max_candles_per_timeframe: int = 1000):
        self.max_candles_per_timeframe = max_candles_per_timeframe
        
        # Cache principal: symbol -> timeframe -> CandleBuffer
        self._candle_cache: Dict[str, Dict[str, CandleBuffer]] = {}
        
        # Cache des ticks récents: symbol -> List[Tick]
        self._tick_cache: Dict[str, List[Tick]] = {}
        self._max_ticks = 1000
        
        # Cache des order books: symbol -> OrderBook
        self._orderbook_cache: Dict[str, OrderBook] = {}
        
    def add_candle(self, candle: Candle):
        """Ajoute une bougie au cache"""
        symbol = candle.symbol
        timeframe = candle.timeframe
        
        if symbol not in self._candle_cache:
            self._candle_cache[symbol] = {}
            
        if timeframe not in self._candle_cache[symbol]:
            self._candle_cache[symbol][timeframe] = CandleBuffer(
                symbol, self.max_candles_per_timeframe
            )
            
        self._candle_cache[symbol][timeframe].add_candle(candle)
        
    def add_tick(self, tick: Tick):
        """Ajoute un tick au cache"""
        symbol = tick.symbol
        
        if symbol not in self._tick_cache:
            self._tick_cache[symbol] = []
            
        self._tick_cache[symbol].append(tick)
        
        # Limite la taille
        if len(self._tick_cache[symbol]) > self._max_ticks:
            self._tick_cache[symbol] = self._tick_cache[symbol][-self._max_ticks:]
            
    def add_orderbook(self, orderbook: OrderBook):
        """Ajoute/met à jour un order book"""
        self._orderbook_cache[orderbook.symbol] = orderbook
        
    def get_candles(self, symbol: str, timeframe: str, count: int = 100) -> List[Candle]:
        """Récupère les bougies pour un symbole/timeframe"""
        if symbol in self._candle_cache and timeframe in self._candle_cache[symbol]:
            return self._candle_cache[symbol][timeframe].get_latest(count)
        return []
        
    def get_ticks(self, symbol: str, count: int = 100) -> List[Tick]:
        """Récupère les ticks récents"""
        if symbol in self._tick_cache:
            return self._tick_cache[symbol][-count:]
        return []
        
    def get_orderbook(self, symbol: str) -> Optional[OrderBook]:
        """Récupère l'order book le plus récent"""
        return self._orderbook_cache.get(symbol)
        
    def get_latest_candle(self, symbol: str, timeframe: str) -> Optional[Candle]:
        """Récupère la dernière bougie"""
        candles = self.get_candles(symbol, timeframe, 1)
        return candles[0] if candles else None
        
    def get_latest_tick(self, symbol: str) -> Optional[Tick]:
        """Récupère le dernier tick"""
        ticks = self.get_ticks(symbol, 1)
        return ticks[0] if ticks else None
        
    def to_pandas(self, symbol: str, timeframe: str) -> pd.DataFrame:
        """Convertit les données en DataFrame pandas"""
        if symbol in self._candle_cache and timeframe in self._candle_cache[symbol]:
            return self._candle_cache[symbol][timeframe].to_pandas()
        return pd.DataFrame()
        
    def get_symbols(self) -> List[str]:
        """Récupère la liste des symboles en cache"""
        return list(self._candle_cache.keys())
        
    def get_timeframes(self, symbol: str) -> List[str]:
        """Récupère les timeframes disponibles pour un symbole"""
        if symbol in self._candle_cache:
            return list(self._candle_cache[symbol].keys())
        return []
        
    def clear_symbol(self, symbol: str):
        """Supprime toutes les données d'un symbole"""
        if symbol in self._candle_cache:
            del self._candle_cache[symbol]
        if symbol in self._tick_cache:
            del self._tick_cache[symbol]
        if symbol in self._orderbook_cache:
            del self._orderbook_cache[symbol]
            
    def clear_all(self):
        """Vide tout le cache"""
        self._candle_cache.clear()
        self._tick_cache.clear()
        self._orderbook_cache.clear()
        
    def get_memory_usage(self) -> Dict[str, int]:
        """Estime l'usage mémoire"""
        candle_count = sum(
            len(buffer) for symbol_cache in self._candle_cache.values()
            for buffer in symbol_cache.values()
        )
        
        tick_count = sum(len(ticks) for ticks in self._tick_cache.values())
        orderbook_count = len(self._orderbook_cache)
        
        return {
            "candles": candle_count,
            "ticks": tick_count,
            "orderbooks": orderbook_count,
            "symbols": len(self._candle_cache)
        }


# Instance globale du cache
market_data_cache = MarketDataCache()
