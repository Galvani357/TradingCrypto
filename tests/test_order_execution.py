#!/usr/bin/env python3
"""
Tests pour l'exécution d'ordres
Validation de la logique de trading et gestion des risques
"""

import pytest
import asyncio
from decimal import Decimal
from datetime import datetime
from unittest.mock import Mock, patch, AsyncMock

from order_execution.order_executor import OrderExecutor, Order, OrderType, OrderStatus, Position
from order_execution.validation import OrderValidator
from core.event_types import OrderRequestEvent


class TestOrderStructures:
    """Tests des structures d'ordres"""
    
    def test_order_creation(self):
        """Test de création d'un ordre"""
        order = Order(
            id="test_order_1",
            client_order_id="client_123",
            symbol="BTC/USDT",
            side="buy",
            order_type=OrderType.LIMIT,
            quantity=Decimal("0.1"),
            price=Decimal("50000"),
            strategy_name="test_strategy",
            exchange="binance"
        )
        
        assert order.symbol == "BTC/USDT"
        assert order.side == "buy"
        assert order.quantity == Decimal("0.1")
        assert order.price == Decimal("50000")
        assert order.status == OrderStatus.PENDING
    
    def test_position_creation(self):
        """Test de création d'une position"""
        position = Position(
            id="pos_1",
            symbol="ETH/USDT",
            side="long",
            quantity=Decimal("1.0"),
            entry_price=Decimal("3000"),
            current_price=Decimal("3100"),
            strategy_name="scalping",
            exchange="coinbase"
        )
        
        assert position.symbol == "ETH/USDT"
        assert position.side == "long"
        assert position.quantity == Decimal("1.0")
        assert position.entry_price == Decimal("3000")
        
        # Test de calcul P&L
        expected_pnl = (Decimal("3100") - Decimal("3000")) * Decimal("1.0")
        assert position.unrealized_pnl == expected_pnl


class TestOrderValidator:
    """Tests du validateur d'ordres"""
    
    @pytest.fixture
    def validator(self):
        """Instance du validateur"""
        return OrderValidator()
    
    def test_valid_order_validation(self, validator):
        """Test de validation d'un ordre valide"""
        valid_order = Order(
            id="test_1",
            client_order_id="client_1",
            symbol="BTC/USDT",
            side="buy",
            order_type=OrderType.LIMIT,
            quantity=Decimal("0.1"),
            price=Decimal("50000")
        )
        
        result = validator.validate_order(valid_order)
        
        assert result.valid == True
        assert result.reason == ""
    
    def test_invalid_quantity_validation(self, validator):
        """Test de validation avec quantité invalide"""
        invalid_order = Order(
            id="test_2",
            client_order_id="client_2",
            symbol="BTC/USDT",
            side="buy",
            order_type=OrderType.LIMIT,
            quantity=Decimal("0"),  # Quantité invalide
            price=Decimal("50000")
        )
        
        result = validator.validate_order(invalid_order)
        
        assert result.valid == False
        assert "quantity" in result.reason.lower()
    
    def test_invalid_price_validation(self, validator):
        """Test de validation avec prix invalide"""
        invalid_order = Order(
            id="test_3",
            client_order_id="client_3",
            symbol="BTC/USDT",
            side="buy",
            order_type=OrderType.LIMIT,
            quantity=Decimal("0.1"),
            price=Decimal("-100")  # Prix négatif
        )
        
        result = validator.validate_order(invalid_order)
        
        assert result.valid == False
        assert "price" in result.reason.lower()
    
    def test_symbol_format_validation(self, validator):
        """Test de validation du format de symbole"""
        invalid_order = Order(
            id="test_4",
            client_order_id="client_4",
            symbol="INVALID_SYMBOL",  # Format invalide
            side="buy",
            order_type=OrderType.LIMIT,
            quantity=Decimal("0.1"),
            price=Decimal("50000")
        )
        
        result = validator.validate_order(invalid_order)
        
        assert result.valid == False
        assert "symbol" in result.reason.lower()


class TestOrderExecutor:
    """Tests de l'exécuteur d'ordres"""
    
    @pytest.fixture
    def executor(self):
        """Instance de l'exécuteur"""
        return OrderExecutor()
    
    def test_executor_initialization(self, executor):
        """Test d'initialisation de l'exécuteur"""
        assert executor._running == False
        assert len(executor._orders) == 0
        assert len(executor._positions) == 0
        assert executor._stats["orders_total"] == 0
    
    @pytest.mark.asyncio
    async def test_executor_startup(self, executor):
        """Test de démarrage de l'exécuteur"""
        with patch.object(executor, '_initialize_exchanges') as mock_init, \
             patch.object(executor, '_subscribe_to_order_requests') as mock_sub, \
             patch.object(executor, '_start_monitoring') as mock_monitor:
            
            mock_init.return_value = None
            mock_sub.return_value = None
            mock_monitor.return_value = None
            
            await executor.start()
            
            assert executor._running == True
            mock_init.assert_called_once()
            mock_sub.assert_called_once()
            mock_monitor.assert_called_once()
    
    @pytest.mark.asyncio
    async def test_order_request_handling(self, executor):
        """Test de gestion d'une demande d'ordre"""
        # Prepare mock
        executor._running = True
        
        # Mock validator
        mock_validator = Mock()
        mock_validation_result = Mock()
        mock_validation_result.valid = True
        mock_validation_result.reason = ""
        mock_validator.validate_order.return_value = mock_validation_result
        executor._validator = mock_validator
        
        # Mock order creation and execution
        with patch.object(executor, '_create_order_from_request') as mock_create, \
             patch.object(executor, '_execute_order') as mock_execute:
            
            mock_order = Mock()
            mock_create.return_value = mock_order
            mock_execute.return_value = None
            
            # Create order request event
            order_request = OrderRequestEvent(
                symbol="BTC/USDT",
                side="buy",
                order_type="limit",
                quantity=Decimal("0.1"),
                price=Decimal("50000"),
                strategy_name="test_strategy"
            )
            
            await executor._handle_order_request(order_request)
            
            mock_create.assert_called_once_with(order_request)
            mock_execute.assert_called_once_with(mock_order)
    
    @pytest.mark.asyncio
    async def test_paper_trading_execution(self, executor):
        """Test d'exécution en mode paper trading"""
        executor._config.paper_trading = True
        executor._running = True
        
        order = Order(
            id="paper_order_1",
            client_order_id="client_paper_1",
            symbol="BTC/USDT",
            side="buy",
            order_type=OrderType.MARKET,
            quantity=Decimal("0.1"),
            strategy_name="test_strategy"
        )
        
        with patch.object(executor, '_execute_paper_order') as mock_paper:
            mock_paper.return_value = True
            
            result = await executor._execute_order(order)
            
            mock_paper.assert_called_once_with(order)
    
    def test_position_management(self, executor):
        """Test de gestion des positions"""
        # Ajoute une position
        position = Position(
            id="pos_test_1",
            symbol="BTC/USDT",
            side="long",
            quantity=Decimal("0.1"),
            entry_price=Decimal("50000"),
            current_price=Decimal("51000")
        )
        
        executor._positions[position.id] = position
        
        # Test de mise à jour du prix
        new_price = Decimal("52000")
        executor._update_position_price(position.id, new_price)
        
        updated_position = executor._positions[position.id]
        assert updated_position.current_price == new_price
        
        # Vérifie le calcul P&L
        expected_pnl = (new_price - position.entry_price) * position.quantity
        assert updated_position.unrealized_pnl == expected_pnl
    
    def test_risk_management_checks(self, executor):
        """Test des vérifications de gestion des risques"""
        # Mock de configuration avec limites
        executor._config.MAX_POSITION_SIZE_USD = 1000
        executor._config.MAX_DAILY_LOSS_USD = 500
        
        # Test d'ordre dépassant la taille maximum
        large_order = Order(
            id="large_order",
            client_order_id="client_large",
            symbol="BTC/USDT",
            side="buy",
            order_type=OrderType.MARKET,
            quantity=Decimal("1.0"),  # 1 BTC à 50k = 50k USD
            price=Decimal("50000")
        )
        
        risk_check = executor._check_risk_limits(large_order)
        assert risk_check == False  # Doit échouer
    
    def test_statistics_tracking(self, executor):
        """Test du suivi des statistiques"""
        initial_total = executor._stats["orders_total"]
        initial_filled = executor._stats["orders_filled"]
        
        # Simule l'exécution d'un ordre
        executor._update_order_statistics("filled")
        
        assert executor._stats["orders_total"] == initial_total + 1
        assert executor._stats["orders_filled"] == initial_filled + 1
    
    @pytest.mark.asyncio
    async def test_emergency_stop_handling(self, executor):
        """Test de gestion de l'arrêt d'urgence"""
        executor._running = True
        
        # Ajoute des ordres et positions de test
        executor._orders["order1"] = Mock()
        executor._positions["pos1"] = Mock()
        
        with patch.object(executor, '_cancel_all_orders') as mock_cancel, \
             patch.object(executor, '_close_all_positions') as mock_close:
            
            mock_cancel.return_value = None
            mock_close.return_value = None
            
            await executor._handle_emergency_stop("Test emergency")
            
            mock_cancel.assert_called_once()
            mock_close.assert_called_once()


class TestOrderExecutionFlow:
    """Tests du flux complet d'exécution"""
    
    @pytest.mark.asyncio
    async def test_complete_buy_order_flow(self):
        """Test du flux complet d'un ordre d'achat"""
        # 1. Création de la demande d'ordre
        order_request = OrderRequestEvent(
            symbol="BTC/USDT",
            side="buy",
            order_type="limit",
            quantity=Decimal("0.1"),
            price=Decimal("50000"),
            strategy_name="test_strategy"
        )
        
        # 2. Validation
        validator = OrderValidator()
        order = Order(
            id="flow_test_1",
            client_order_id="client_flow_1",
            symbol=order_request.symbol,
            side=order_request.side,
            order_type=OrderType.LIMIT,
            quantity=order_request.quantity,
            price=order_request.price
        )
        
        validation_result = validator.validate_order(order)
        assert validation_result.valid == True
        
        # 3. Simulation d'exécution
        order.status = OrderStatus.FILLED
        order.filled_quantity = order.quantity
        order.average_price = order.price
        
        # 4. Création de position
        position = Position(
            id="pos_flow_1",
            symbol=order.symbol,
            side="long",
            quantity=order.filled_quantity,
            entry_price=order.average_price,
            current_price=order.average_price
        )
        
        assert position.quantity == order.quantity
        assert position.entry_price == order.price
    
    @pytest.mark.asyncio
    async def test_stop_loss_execution(self):
        """Test d'exécution d'un stop-loss"""
        # Position longue
        position = Position(
            id="pos_sl_test",
            symbol="BTC/USDT",
            side="long",
            quantity=Decimal("0.1"),
            entry_price=Decimal("50000"),
            current_price=Decimal("48000")  # Prix en baisse
        )
        
        # Prix de stop-loss
        stop_loss_price = Decimal("48500")
        
        # Simule le déclenchement
        if position.current_price <= stop_loss_price:
            # Ordre de vente automatique
            stop_order = Order(
                id="stop_order_1",
                client_order_id="stop_client_1",
                symbol=position.symbol,
                side="sell",
                order_type=OrderType.MARKET,
                quantity=position.quantity
            )
            
            assert stop_order.side == "sell"
            assert stop_order.quantity == position.quantity
            assert stop_order.order_type == OrderType.MARKET
    
    def test_performance_metrics_calculation(self):
        """Test de calcul des métriques de performance"""
        # Historique de trades simulé
        trades = [
            {"pnl": Decimal("100"), "win": True},
            {"pnl": Decimal("-50"), "win": False},
            {"pnl": Decimal("200"), "win": True},
            {"pnl": Decimal("-30"), "win": False},
            {"pnl": Decimal("150"), "win": True}
        ]
        
        # Calcul des métriques
        total_trades = len(trades)
        winning_trades = sum(1 for t in trades if t["win"])
        total_pnl = sum(t["pnl"] for t in trades)
        
        win_rate = winning_trades / total_trades
        avg_win = sum(t["pnl"] for t in trades if t["win"]) / winning_trades
        avg_loss = sum(t["pnl"] for t in trades if not t["win"]) / (total_trades - winning_trades)
        
        assert win_rate == 0.6  # 60%
        assert total_pnl == Decimal("370")
        assert avg_win > abs(avg_loss)  # Profit factor > 1


if __name__ == "__main__":
    pytest.main([__file__, "-v"])