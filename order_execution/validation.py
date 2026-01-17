"""
Validation des ordres avant exécution
Vérifications de tailles min/max, frais, liquidité
"""

from typing import Dict, List, Optional, Any
from decimal import Decimal
from dataclasses import dataclass

from config.exchanges_config import EXCHANGES_MANAGER
from config.settings import TRADING_CONFIG
from data_collection.data_structures import market_data_cache
from utils.logger import get_logger


@dataclass
class ValidationResult:
    """Résultat de validation d'ordre"""
    valid: bool
    reason: str = ""
    warnings: List[str] = None
    suggested_modifications: Dict[str, Any] = None
    
    def __post_init__(self):
        if self.warnings is None:
            self.warnings = []
        if self.suggested_modifications is None:
            self.suggested_modifications = {}


class OrderValidator:
    """
    Validateur d'ordres
    Effectue toutes les vérifications nécessaires avant exécution
    """
    
    def __init__(self):
        self.logger = get_logger(__name__)
        self._exchanges_config = EXCHANGES_MANAGER
        self._trading_config = TRADING_CONFIG
        
    async def validate_order(self, order) -> ValidationResult:
        """
        Valide un ordre complet
        
        Args:
            order: Ordre à valider
            
        Returns:
            ValidationResult: Résultat de la validation
        """
        try:
            # 1. Validation de base
            basic_result = await self._validate_basic_parameters(order)
            if not basic_result.valid:
                return basic_result
                
            # 2. Validation exchange-specific
            exchange_result = await self._validate_exchange_requirements(order)
            if not exchange_result.valid:
                return exchange_result
                
            # 3. Validation des tailles
            size_result = await self._validate_order_sizes(order)
            if not size_result.valid:
                return size_result
                
            # 4. Validation de la liquidité
            liquidity_result = await self._validate_liquidity(order)
            if not liquidity_result.valid:
                return liquidity_result
                
            # 5. Validation des prix
            price_result = await self._validate_price_levels(order)
            if not price_result.valid:
                return price_result
                
            # 6. Validation des frais
            fees_result = await self._validate_fees_and_costs(order)
            if not fees_result.valid:
                return fees_result
                
            # Compile les warnings
            all_warnings = []
            for result in [basic_result, exchange_result, size_result, liquidity_result, price_result, fees_result]:
                all_warnings.extend(result.warnings)
                
            return ValidationResult(
                valid=True,
                reason="Order validation passed",
                warnings=all_warnings
            )
            
        except Exception as e:
            self.logger.error(f"Error validating order: {e}")
            return ValidationResult(
                valid=False,
                reason=f"Validation error: {str(e)}"
            )
            
    async def _validate_basic_parameters(self, order) -> ValidationResult:
        """Valide les paramètres de base"""
        warnings = []
        
        # Vérification du symbole
        if not order.symbol or '/' not in order.symbol:
            return ValidationResult(
                valid=False,
                reason="Invalid symbol format"
            )
            
        # Vérification du side
        if order.side not in ["buy", "sell"]:
            return ValidationResult(
                valid=False,
                reason="Invalid order side (must be 'buy' or 'sell')"
            )
            
        # Vérification de la quantité
        if order.quantity <= 0:
            return ValidationResult(
                valid=False,
                reason="Order quantity must be positive"
            )
            
        # Vérification du type d'ordre
        if order.order_type.value not in ["market", "limit", "stop_loss", "stop_limit"]:
            return ValidationResult(
                valid=False,
                reason="Unsupported order type"
            )
            
        # Vérification du prix pour les ordres limit
        if order.order_type.value in ["limit", "stop_limit"] and not order.price:
            return ValidationResult(
                valid=False,
                reason="Price required for limit orders"
            )
            
        if order.price and order.price <= 0:
            return ValidationResult(
                valid=False,
                reason="Order price must be positive"
            )
            
        # Vérification du stop price
        if order.order_type.value in ["stop_loss", "stop_limit"] and not order.stop_price:
            return ValidationResult(
                valid=False,
                reason="Stop price required for stop orders"
            )
            
        if order.stop_price and order.stop_price <= 0:
            return ValidationResult(
                valid=False,
                reason="Stop price must be positive"
            )
            
        return ValidationResult(
            valid=True,
            warnings=warnings
        )
        
    async def _validate_exchange_requirements(self, order) -> ValidationResult:
        """Valide les exigences spécifiques à l'exchange"""
        warnings = []
        
        try:
            if order.exchange == "paper":
                # Paper trading: pas de contraintes spéciales
                return ValidationResult(valid=True, warnings=warnings)
                
            # Récupère la configuration de l'exchange
            exchange_config = self._exchanges_config.get_config(order.exchange)
            
            # Vérifie la configuration de la paire
            pair_config = self._exchanges_config.get_pair_config(order.exchange, order.symbol)
            
            # Vérification de la précision des prix
            if order.price:
                price_precision = pair_config.get("price_precision", 4)
                price_str = f"{order.price:.{price_precision}f}"
                if Decimal(price_str) != order.price:
                    warnings.append(f"Price will be rounded to {price_precision} decimals")
                    
            # Vérification de la précision des quantités
            qty_precision = pair_config.get("qty_precision", 3)
            qty_str = f"{order.quantity:.{qty_precision}f}"
            if Decimal(qty_str) != order.quantity:
                warnings.append(f"Quantity will be rounded to {qty_precision} decimals")
                
            return ValidationResult(
                valid=True,
                warnings=warnings
            )
            
        except Exception as e:
            return ValidationResult(
                valid=False,
                reason=f"Exchange validation error: {str(e)}"
            )
            
    async def _validate_order_sizes(self, order) -> ValidationResult:
        """Valide les tailles d'ordre (min/max)"""
        warnings = []
        
        try:
            if order.exchange == "paper":
                # Paper trading: seuils minimaux basiques
                min_order_value = Decimal("10.0")  # 10 USDT minimum
                
                estimated_price = order.price or await self._get_estimated_price(order.symbol)
                if not estimated_price:
                    warnings.append("Cannot estimate order value without price data")
                    return ValidationResult(valid=True, warnings=warnings)
                    
                order_value = order.quantity * estimated_price
                
                if order_value < min_order_value:
                    return ValidationResult(
                        valid=False,
                        reason=f"Order value too small: {order_value} < {min_order_value} USDT"
                    )
                    
                return ValidationResult(valid=True, warnings=warnings)
                
            # Exchange réel
            exchange_config = self._exchanges_config.get_config(order.exchange)
            pair_config = self._exchanges_config.get_pair_config(order.exchange, order.symbol)
            
            # Taille minimale de l'ordre
            min_order_size = pair_config.get("min_order_size", Decimal("10.0"))
            min_qty = pair_config.get("min_qty", Decimal("0.001"))
            min_price = pair_config.get("min_price", Decimal("0.0001"))
            
            # Vérification quantité minimale
            if order.quantity < min_qty:
                return ValidationResult(
                    valid=False,
                    reason=f"Quantity too small: {order.quantity} < {min_qty}"
                )
                
            # Vérification prix minimal
            if order.price and order.price < min_price:
                return ValidationResult(
                    valid=False,
                    reason=f"Price too low: {order.price} < {min_price}"
                )
                
            # Vérification valeur minimale de l'ordre
            estimated_price = order.price or await self._get_estimated_price(order.symbol)
            if estimated_price:
                order_value = order.quantity * estimated_price
                
                if order_value < min_order_size:
                    return ValidationResult(
                        valid=False,
                        reason=f"Order value too small: {order_value} < {min_order_size}"
                    )
                    
            # Vérification des limites maximales (configurable)
            max_order_value = Decimal("10000.0")  # 10k USDT max par ordre
            if estimated_price:
                order_value = order.quantity * estimated_price
                if order_value > max_order_value:
                    warnings.append(f"Large order value: {order_value} USDT")
                    
            return ValidationResult(
                valid=True,
                warnings=warnings
            )
            
        except Exception as e:
            return ValidationResult(
                valid=False,
                reason=f"Size validation error: {str(e)}"
            )
            
    async def _validate_liquidity(self, order) -> ValidationResult:
        """Valide la liquidité disponible"""
        warnings = []
        
        try:
            # Récupère l'order book
            orderbook = market_data_cache.get_orderbook(order.symbol)
            
            if not orderbook:
                warnings.append("No orderbook data available for liquidity check")
                return ValidationResult(valid=True, warnings=warnings)
                
            # Vérifie le spread
            if orderbook.spread_percent and orderbook.spread_percent > 2.0:  # 2%
                warnings.append(f"Wide spread detected: {orderbook.spread_percent:.2f}%")
                
            # Vérifie la liquidité selon le type d'ordre
            if order.order_type.value == "market":
                # Pour les ordres market, vérifie la liquidité disponible
                side_to_check = "asks" if order.side == "buy" else "bids"
                levels = orderbook.asks if order.side == "buy" else orderbook.bids
                
                if not levels:
                    return ValidationResult(
                        valid=False,
                        reason=f"No {side_to_check} available in orderbook"
                    )
                    
                # Vérifie qu'il y a assez de liquidité pour l'ordre
                available_quantity = sum(level.quantity for level in levels[:5])  # Top 5 levels
                
                if order.quantity > available_quantity:
                    return ValidationResult(
                        valid=False,
                        reason=f"Insufficient liquidity: need {order.quantity}, available {available_quantity}"
                    )
                elif order.quantity > available_quantity * Decimal("0.5"):
                    warnings.append("Order size is significant compared to available liquidity")
                    
            return ValidationResult(
                valid=True,
                warnings=warnings
            )
            
        except Exception as e:
            return ValidationResult(
                valid=False,
                reason=f"Liquidity validation error: {str(e)}"
            )
            
    async def _validate_price_levels(self, order) -> ValidationResult:
        """Valide les niveaux de prix"""
        warnings = []
        
        try:
            # Récupère le prix de marché actuel
            current_price = await self._get_current_market_price(order.symbol)
            
            if not current_price:
                warnings.append("Cannot validate price levels without market data")
                return ValidationResult(valid=True, warnings=warnings)
                
            if order.order_type.value in ["limit", "stop_limit"]:
                if not order.price:
                    return ValidationResult(
                        valid=False,
                        reason="Price required for limit orders"
                    )
                    
                # Vérifie que le prix n'est pas trop éloigné du marché
                price_diff_percent = abs(float((order.price - current_price) / current_price)) * 100
                
                if price_diff_percent > 10.0:  # Plus de 10% d'écart
                    warnings.append(f"Price significantly different from market: {price_diff_percent:.1f}%")
                    
                # Vérifie la logique des prix limit
                if order.side == "buy" and order.price > current_price * Decimal("1.05"):
                    warnings.append("Buy limit price significantly above market (will execute immediately)")
                elif order.side == "sell" and order.price < current_price * Decimal("0.95"):
                    warnings.append("Sell limit price significantly below market (will execute immediately)")
                    
            # Validation des stop orders
            if order.order_type.value in ["stop_loss", "stop_limit"]:
                if not order.stop_price:
                    return ValidationResult(
                        valid=False,
                        reason="Stop price required for stop orders"
                    )
                    
                # Vérifie la logique des stop prices
                if order.side == "buy" and order.stop_price < current_price:
                    return ValidationResult(
                        valid=False,
                        reason="Buy stop price must be above current market price"
                    )
                elif order.side == "sell" and order.stop_price > current_price:
                    return ValidationResult(
                        valid=False,
                        reason="Sell stop price must be below current market price"
                    )
                    
            return ValidationResult(
                valid=True,
                warnings=warnings
            )
            
        except Exception as e:
            return ValidationResult(
                valid=False,
                reason=f"Price validation error: {str(e)}"
            )
            
    async def _validate_fees_and_costs(self, order) -> ValidationResult:
        """Valide les frais et coûts estimés"""
        warnings = []
        
        try:
            # Estime les frais de trading
            estimated_fees = await self._estimate_trading_fees(order)
            
            if estimated_fees:
                # Vérifie que les frais ne sont pas excessifs
                estimated_price = order.price or await self._get_estimated_price(order.symbol)
                if estimated_price:
                    order_value = order.quantity * estimated_price
                    fee_percentage = (estimated_fees / order_value) * 100
                    
                    if fee_percentage > 1.0:  # Plus de 1% de frais
                        warnings.append(f"High estimated fees: {fee_percentage:.2f}% of order value")
                    elif fee_percentage > 0.5:
                        warnings.append(f"Moderate fees: {fee_percentage:.2f}% of order value")
                        
            # Vérifie les coûts de slippage potentiels pour les ordres market
            if order.order_type.value == "market":
                estimated_slippage = await self._estimate_slippage(order)
                if estimated_slippage and estimated_slippage > 0.5:  # Plus de 0.5%
                    warnings.append(f"Potential high slippage: {estimated_slippage:.2f}%")
                    
            return ValidationResult(
                valid=True,
                warnings=warnings
            )
            
        except Exception as e:
            return ValidationResult(
                valid=False,
                reason=f"Fees validation error: {str(e)}"
            )
            
    # === MÉTHODES UTILITAIRES ===
    
    async def _get_current_market_price(self, symbol: str) -> Optional[Decimal]:
        """Récupère le prix de marché actuel"""
        try:
            # Essaie d'abord l'order book
            orderbook = market_data_cache.get_orderbook(symbol)
            if orderbook and orderbook.mid_price:
                return orderbook.mid_price
                
            # Sinon utilise la dernière bougie
            latest_candle = market_data_cache.get_latest_candle(symbol, "5m")
            if latest_candle:
                return latest_candle.close_price
                
            return None
            
        except Exception as e:
            self.logger.error(f"Error getting market price for {symbol}: {e}")
            return None
            
    async def _get_estimated_price(self, symbol: str) -> Optional[Decimal]:
        """Estime le prix d'exécution"""
        return await self._get_current_market_price(symbol)
        
    async def _estimate_trading_fees(self, order) -> Optional[Decimal]:
        """Estime les frais de trading"""
        try:
            if order.exchange == "paper":
                # Paper trading: frais simulés
                fee_rate = Decimal("0.001")  # 0.1%
            else:
                # Exchange réel
                exchange_config = self._exchanges_config.get_config(order.exchange)
                fee_rate = Decimal(str(exchange_config.taker_fee))  # Assume taker fee
                
            estimated_price = order.price or await self._get_estimated_price(order.symbol)
            if not estimated_price:
                return None
                
            order_value = order.quantity * estimated_price
            estimated_fees = order_value * fee_rate
            
            return estimated_fees
            
        except Exception as e:
            self.logger.error(f"Error estimating fees: {e}")
            return None
            
    async def _estimate_slippage(self, order) -> Optional[float]:
        """Estime le slippage pour un ordre market"""
        try:
            orderbook = market_data_cache.get_orderbook(order.symbol)
            if not orderbook:
                return None
                
            current_price = orderbook.mid_price
            if not current_price:
                return None
                
            # Simule l'exécution dans l'order book
            levels = orderbook.asks if order.side == "buy" else orderbook.bids
            
            remaining_qty = order.quantity
            total_cost = Decimal("0")
            
            for level in levels:
                if remaining_qty <= 0:
                    break
                    
                qty_at_level = min(remaining_qty, level.quantity)
                total_cost += qty_at_level * level.price
                remaining_qty -= qty_at_level
                
            if remaining_qty > 0:
                # Pas assez de liquidité
                return 10.0  # Slippage très élevé
                
            avg_execution_price = total_cost / order.quantity
            slippage_percent = abs(float((avg_execution_price - current_price) / current_price)) * 100
            
            return slippage_percent
            
        except Exception as e:
            self.logger.error(f"Error estimating slippage: {e}")
            return None
            
    # === MÉTHODES PUBLIQUES ===
    
    async def validate_symbol(self, symbol: str, exchange: str = None) -> ValidationResult:
        """Valide qu'un symbole est tradable"""
        try:
            if not symbol or '/' not in symbol:
                return ValidationResult(
                    valid=False,
                    reason="Invalid symbol format"
                )
                
            # Vérifie les données de marché
            latest_candle = market_data_cache.get_latest_candle(symbol, "5m")
            if not latest_candle:
                return ValidationResult(
                    valid=False,
                    reason="No market data available for symbol"
                )
                
            # Vérifie la configuration exchange si spécifiée
            if exchange and exchange != "paper":
                try:
                    pair_config = self._exchanges_config.get_pair_config(exchange, symbol)
                    if not pair_config:
                        return ValidationResult(
                            valid=False,
                            reason=f"Symbol not supported on {exchange}"
                        )
                except Exception:
                    return ValidationResult(
                        valid=False,
                        reason=f"Symbol configuration not found for {exchange}"
                    )
                    
            return ValidationResult(valid=True)
            
        except Exception as e:
            return ValidationResult(
                valid=False,
                reason=f"Symbol validation error: {str(e)}"
            )
            
    async def get_order_limits(self, symbol: str, exchange: str = None) -> Dict[str, Any]:
        """Récupère les limites d'ordre pour un symbole"""
        try:
            if exchange is None or exchange == "paper":
                return {
                    "min_order_size": Decimal("10.0"),
                    "min_quantity": Decimal("0.001"),
                    "min_price": Decimal("0.0001"),
                    "price_precision": 4,
                    "quantity_precision": 3
                }
                
            pair_config = self._exchanges_config.get_pair_config(exchange, symbol)
            return {
                "min_order_size": pair_config.get("min_order_size", Decimal("10.0")),
                "min_quantity": pair_config.get("min_qty", Decimal("0.001")),
                "min_price": pair_config.get("min_price", Decimal("0.0001")),
                "price_precision": pair_config.get("price_precision", 4),
                "quantity_precision": pair_config.get("qty_precision", 3)
            }
            
        except Exception as e:
            self.logger.error(f"Error getting order limits: {e}")
            return {}
            
    def is_valid_order_type(self, order_type: str) -> bool:
        """Vérifie si un type d'ordre est valide"""
        return order_type in ["market", "limit", "stop_loss", "stop_limit"]
        
    def is_valid_side(self, side: str) -> bool:
        """Vérifie si un side d'ordre est valide"""
        return side in ["buy", "sell"]
