"""
Configuration des exchanges (Binance, Coinbase, Bitget)
APIs, endpoints, paramètres spécifiques
"""

import os
from typing import Dict, Any, Optional, List
from pydantic import BaseModel, validator
from decimal import Decimal


class ExchangeConfig(BaseModel):
    """Configuration de base pour un exchange"""
    name: str
    api_key: Optional[str] = None
    api_secret: Optional[str] = None
    api_passphrase: Optional[str] = None  # Pour Coinbase Pro
    sandbox: bool = True  # Mode test par défaut
    testnet: bool = True
    
    # URLs
    rest_url: Optional[str] = None
    websocket_url: Optional[str] = None
    
    # Limites
    rate_limit_per_minute: int = 1200
    max_positions: int = 50
    
    # Frais
    maker_fee: float = 0.001  # 0.1%
    taker_fee: float = 0.001  # 0.1%
    
    # Tailles minimales par défaut
    min_order_size: Decimal = Decimal("10.0")
    min_price_increment: Decimal = Decimal("0.0001")
    min_quantity_increment: Decimal = Decimal("0.001")


class BinanceConfig(ExchangeConfig):
    """Configuration spécifique Binance"""
    name: str = "binance"
    
    # URLs Binance
    rest_url: str = "https://testnet.binance.vision"  # Testnet par défaut
    websocket_url: str = "wss://testnet.binance.vision/ws"
    
    # URLs production (activées si sandbox=False)
    prod_rest_url: str = "https://api.binance.com"
    prod_websocket_url: str = "wss://stream.binance.com:9443/ws"
    
    # Limites Binance
    rate_limit_per_minute: int = 1200
    max_orders_per_second: int = 10
    max_orders_per_day: int = 200000
    
    # Frais Binance (avec BNB discount)
    maker_fee: float = 0.0009  # 0.09%
    taker_fee: float = 0.001   # 0.1%
    
    # Tailles minimales (exemples pour USDT pairs)
    pair_configs: Dict[str, Dict[str, Any]] = {
        "SHIB/USDT": {
            "min_order_size": Decimal("10.0"),
            "min_price": Decimal("0.00000001"),
            "min_qty": Decimal("1000.0"),
            "price_precision": 8,
            "qty_precision": 0
        },
        "DOGE/USDT": {
            "min_order_size": Decimal("10.0"),
            "min_price": Decimal("0.00001"),
            "min_qty": Decimal("1.0"),
            "price_precision": 5,
            "qty_precision": 1
        },
        "PEPE/USDT": {
            "min_order_size": Decimal("10.0"),
            "min_price": Decimal("0.00000001"),
            "min_qty": Decimal("100000.0"),
            "price_precision": 8,
            "qty_precision": 0
        }
    }
    
    @validator('rest_url')
    def set_production_url(cls, v, values):
        if not values.get('sandbox', True):
            return values.get('prod_rest_url', v)
        return v


class CoinbaseConfig(ExchangeConfig):
    """Configuration spécifique Coinbase Pro"""
    name: str = "coinbase"
    
    # URLs Coinbase
    rest_url: str = "https://api-public.sandbox.pro.coinbase.com"  # Sandbox
    websocket_url: str = "wss://ws-feed-public.sandbox.pro.coinbase.com"
    
    # URLs production
    prod_rest_url: str = "https://api.pro.coinbase.com"
    prod_websocket_url: str = "wss://ws-feed.pro.coinbase.com"
    
    # Limites Coinbase
    rate_limit_per_minute: int = 600
    max_orders_per_second: int = 5
    
    # Frais Coinbase Pro
    maker_fee: float = 0.005   # 0.5%
    taker_fee: float = 0.005   # 0.5%
    
    # Configuration des pairs (notation Coinbase: BTC-USD)
    pair_configs: Dict[str, Dict[str, Any]] = {
        "DOGE-USD": {
            "min_order_size": Decimal("10.0"),
            "min_price": Decimal("0.0001"),
            "min_qty": Decimal("1.0"),
            "price_precision": 4,
            "qty_precision": 2
        }
    }


class BitgetConfig(ExchangeConfig):
    """Configuration spécifique Bitget"""
    name: str = "bitget"
    
    # URLs Bitget
    rest_url: str = "https://api.bitget.com"
    websocket_url: str = "wss://ws.bitget.com/spot/v1/stream"
    
    # Limites Bitget
    rate_limit_per_minute: int = 1000
    max_orders_per_second: int = 20
    
    # Frais Bitget
    maker_fee: float = 0.001   # 0.1%
    taker_fee: float = 0.001   # 0.1%
    
    # Configuration des pairs
    pair_configs: Dict[str, Dict[str, Any]] = {
        "SHIBUSDT": {
            "min_order_size": Decimal("10.0"),
            "min_price": Decimal("0.00000001"),
            "min_qty": Decimal("1000.0"),
            "price_precision": 8,
            "qty_precision": 0
        }
    }


class ExchangesManager:
    """Gestionnaire des configurations d'exchanges"""
    
    def __init__(self):
        self.configs = {
            "binance": BinanceConfig(),
            "coinbase": CoinbaseConfig(), 
            "bitget": BitgetConfig()
        }
        self._load_credentials()
    
    def _load_credentials(self):
        """Charge les credentials depuis les variables d'environnement"""
        for exchange_name, config in self.configs.items():
            # Binance
            if exchange_name == "binance":
                config.api_key = os.getenv("BINANCE_API_KEY")
                config.api_secret = os.getenv("BINANCE_API_SECRET")
                config.sandbox = os.getenv("BINANCE_TESTNET", "true").lower() == "true"
            
            # Coinbase
            elif exchange_name == "coinbase":
                config.api_key = os.getenv("COINBASE_API_KEY")
                config.api_secret = os.getenv("COINBASE_API_SECRET")
                config.api_passphrase = os.getenv("COINBASE_PASSPHRASE")
                config.sandbox = os.getenv("COINBASE_SANDBOX", "true").lower() == "true"
            
            # Bitget
            elif exchange_name == "bitget":
                config.api_key = os.getenv("BITGET_API_KEY")
                config.api_secret = os.getenv("BITGET_API_SECRET")
                config.api_passphrase = os.getenv("BITGET_PASSPHRASE")
    
    def get_config(self, exchange_name: str) -> ExchangeConfig:
        """Récupère la configuration d'un exchange"""
        if exchange_name not in self.configs:
            raise ValueError(f"Exchange '{exchange_name}' not supported")
        return self.configs[exchange_name]
    
    def get_pair_config(self, exchange_name: str, pair: str) -> Dict[str, Any]:
        """Récupère la configuration d'une paire sur un exchange"""
        config = self.get_config(exchange_name)
        if hasattr(config, 'pair_configs') and pair in config.pair_configs:
            return config.pair_configs[pair]
        
        # Configuration par défaut
        return {
            "min_order_size": config.min_order_size,
            "min_price": config.min_price_increment,
            "min_qty": config.min_quantity_increment,
            "price_precision": 4,
            "qty_precision": 3
        }
    
    def validate_credentials(self, exchange_name: str) -> bool:
        """Valide que les credentials sont présents"""
        config = self.get_config(exchange_name)
        
        if not config.api_key or not config.api_secret:
            return False
        
        # Coinbase et Bitget requièrent une passphrase
        if exchange_name in ["coinbase", "bitget"] and not config.api_passphrase:
            return False
        
        return True
    
    def get_active_exchanges(self) -> List[str]:
        """Retourne la liste des exchanges avec credentials valides"""
        active = []
        for exchange_name in self.configs.keys():
            if self.validate_credentials(exchange_name):
                active.append(exchange_name)
        return active


# Instance globale
EXCHANGES_MANAGER = ExchangesManager()

# Exports pour faciliter l'importation
BINANCE_CONFIG = EXCHANGES_MANAGER.get_config("binance")
COINBASE_CONFIG = EXCHANGES_MANAGER.get_config("coinbase")
BITGET_CONFIG = EXCHANGES_MANAGER.get_config("bitget")
