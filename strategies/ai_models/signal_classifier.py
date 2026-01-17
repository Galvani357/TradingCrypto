# Pour permettre l'import direct depuis le package
class SignalClassifier:
    pass
"""
Signal Classifier - Hybrid IA + Rules-based classification for buy/sell signals
Combines machine learning with traditional technical analysis rules
"""

import numpy as np
import pandas as pd
from typing import Dict, List, Tuple, Optional, Union
import lightgbm as lgb
import xgboost as xgb
from sklearn.ensemble import RandomForestClassifier, VotingClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score
import joblib
from pathlib import Path
import json

from utils.logger import setup_logger


class SignalClassifier:
    """
    Hybrid signal classifier combining:
    - Gradient Boosting (LightGBM/XGBoost)
    - Random Forest
    - Rule-based technical analysis
    - Ensemble voting for robust predictions
    """
    
    def __init__(self, config: Dict):
        self.logger = setup_logger("SignalClassifier")
        self.config = config
        
        # Model configuration
        self.use_lightgbm = config.get('use_lightgbm', True)
        self.use_xgboost = config.get('use_xgboost', True)
        self.use_random_forest = config.get('use_random_forest', True)
        self.ensemble_method = config.get('ensemble_method', 'soft')  # 'hard' or 'soft'
        
        # Feature engineering parameters
        self.lookback_periods = config.get('lookback_periods', [5, 10, 20, 50])
        self.technical_indicators = config.get('technical_indicators', [
            'rsi', 'macd', 'bb_position', 'atr', 'adx', 'volume_ratio'
        ])
        
        # Model parameters
        self.test_size = config.get('test_size', 0.2)
        self.cv_folds = config.get('cv_folds', 5)
        self.random_state = config.get('random_state', 42)
        
        # Thresholds for classification
        self.buy_threshold = config.get('buy_threshold', 0.6)
        self.sell_threshold = config.get('sell_threshold', 0.4)
        self.confidence_threshold = config.get('confidence_threshold', 0.7)
        
        # Models
        self.models: Dict[str, any] = {}
        self.scaler: Optional[StandardScaler] = None
        self.feature_importance: Dict[str, float] = {}
        
        # Model paths
        self.model_dir = Path(config.get('model_dir', './models/signal_classifier'))
        self.model_dir.mkdir(parents=True, exist_ok=True)
        
        # Rule weights for hybrid approach
        self.rule_weights = {
            'trend_following': 0.2,
            'mean_reversion': 0.2,
            'momentum': 0.2,
            'volume': 0.1,
            'volatility': 0.1,
            'ml_prediction': 0.2
        }
        
        # Performance tracking
        self.performance_metrics: Dict[str, float] = {}
        
        # Initialize models
        self._initialize_models()
        self._load_models()
    
    def _initialize_models(self):
        """Initialize machine learning models"""
        # LightGBM
        if self.use_lightgbm:
            self.models['lightgbm'] = lgb.LGBMClassifier(
                n_estimators=200,
                learning_rate=0.05,
                max_depth=6,
                num_leaves=31,
                subsample=0.8,
                colsample_bytree=0.8,
                random_state=self.random_state,
                n_jobs=-1,
                verbosity=-1
            )
        
        # XGBoost
        if self.use_xgboost:
            self.models['xgboost'] = xgb.XGBClassifier(
                n_estimators=200,
                learning_rate=0.05,
                max_depth=6,
                subsample=0.8,
                colsample_bytree=0.8,
                random_state=self.random_state,
                n_jobs=-1,
                verbosity=0
            )
        
        # Random Forest
        if self.use_random_forest:
            self.models['random_forest'] = RandomForestClassifier(
                n_estimators=200,
                max_depth=10,
                min_samples_split=5,
                min_samples_leaf=2,
                random_state=self.random_state,
                n_jobs=-1
            )
        
        # Create ensemble if multiple models
        if len(self.models) > 1:
            self.models['ensemble'] = VotingClassifier(
                estimators=list(self.models.items()),
                voting=self.ensemble_method,
                n_jobs=-1
            )
    
    def engineer_features(self, data: pd.DataFrame) -> pd.DataFrame:
        """Create advanced features for classification"""
        df = data.copy()
        
        # Price-based features
        for period in self.lookback_periods:
            # Returns
            df[f'returns_{period}'] = df['close'].pct_change(period)
            df[f'log_returns_{period}'] = np.log(df['close'] / df['close'].shift(period))
            
            # Moving averages
            df[f'sma_{period}'] = df['close'].rolling(window=period).mean()
            df[f'ema_{period}'] = df['close'].ewm(span=period, adjust=False).mean()
            
            # Price position
            df[f'price_position_{period}'] = (df['close'] - df[f'sma_{period}']) / df[f'sma_{period}']
            
            # Volatility
            df[f'volatility_{period}'] = df['returns_1'].rolling(window=period).std()
            
            # High/Low features
            df[f'high_low_ratio_{period}'] = df['high'].rolling(period).max() / df['low'].rolling(period).min()
            df[f'close_to_high_{period}'] = (df['close'] - df['low'].rolling(period).min()) / (
                df['high'].rolling(period).max() - df['low'].rolling(period).min()
            )
        
        # Volume features
        df['volume_sma_20'] = df['volume'].rolling(window=20).mean()
        df['volume_ratio'] = df['volume'] / df['volume_sma_20']
        df['volume_trend'] = df['volume'].rolling(window=5).mean() / df['volume'].rolling(window=20).mean()
        
        # Technical indicators (assuming they exist in data)
        # Additional feature engineering for existing indicators
        if 'rsi' in df.columns:
            df['rsi_overbought'] = (df['rsi'] > 70).astype(int)
            df['rsi_oversold'] = (df['rsi'] < 30).astype(int)
            df['rsi_divergence'] = df['rsi'].diff() * df['close'].pct_change()
        
        if 'macd' in df.columns and 'macd_signal' in df.columns:
            df['macd_histogram'] = df['macd'] - df['macd_signal']
            df['macd_cross'] = np.where(
                (df['macd'] > df['macd_signal']) & (df['macd'].shift(1) <= df['macd_signal'].shift(1)), 1,
                np.where(
                    (df['macd'] < df['macd_signal']) & (df['macd'].shift(1) >= df['macd_signal'].shift(1)), -1, 0
                )
            )
        
        # Market microstructure features
        df['spread'] = df['high'] - df['low']
        df['spread_ratio'] = df['spread'] / df['close']
        df['close_location'] = (df['close'] - df['low']) / df['spread']
        
        # Candlestick patterns (simplified)
        df['doji'] = (abs(df['close'] - df['open']) / df['spread'] < 0.1).astype(int)
        df['hammer'] = ((df['close'] > df['open']) & 
                       (df['close_location'] > 0.7) & 
                       (df['spread_ratio'] > df['spread_ratio'].rolling(20).mean())).astype(int)
        
        # Time-based features
        if 'timestamp' in df.columns:
            df['hour'] = pd.to_datetime(df['timestamp']).dt.hour
            df['day_of_week'] = pd.to_datetime(df['timestamp']).dt.dayofweek
            df['is_weekend'] = df['day_of_week'].isin([5, 6]).astype(int)
        
        # Interaction features
        df['volume_price_trend'] = df['volume_ratio'] * df['price_position_20']
        df['volatility_volume'] = df['volatility_20'] * df['volume_ratio']
        
        # Drop NaN values
        df = df.ffill().bfill()
        df = df.replace([np.inf, -np.inf], np.nan)
        df = df.dropna()
        
        return df
    
    def prepare_labels(self, data: pd.DataFrame, lookahead: int = 5) -> pd.Series:
        """Create labels for training (1: buy, 0: hold, -1: sell)"""
        # Calculate future returns
        future_returns = data['close'].shift(-lookahead) / data['close'] - 1
        
        # Create labels based on returns
        labels = pd.Series(index=data.index, dtype=int)
        labels[future_returns > 0.01] = 1  # Buy if >1% gain expected
        labels[future_returns < -0.01] = -1  # Sell if >1% loss expected
        labels[(future_returns >= -0.01) & (future_returns <= 0.01)] = 0  # Hold
        
        # Remove last rows without future data
        labels = labels[:-lookahead]
        
        return labels
    
    def train(self, training_data: pd.DataFrame):
        """Train the signal classifier"""
        self.logger.info("Starting signal classifier training...")
        
        # Engineer features
        features_df = self.engineer_features(training_data)
        
        # Prepare labels
        labels = self.prepare_labels(features_df)
        
        # Align features and labels
        features_df = features_df.iloc[:len(labels)]
        
        # Select feature columns
        feature_columns = [col for col in features_df.columns if col not in [
            'open', 'high', 'low', 'close', 'volume', 'timestamp'
        ]]
        
        X = features_df[feature_columns].values
        y = labels.values
        
        # Remove samples with NaN labels
        mask = ~np.isnan(y)
        X = X[mask]
        y = y[mask]
        
        # Convert to binary classification (buy/not-buy)
        y_binary = (y == 1).astype(int)
        
        # Split data
        X_train, X_test, y_train, y_test = train_test_split(
            X, y_binary, test_size=self.test_size, random_state=self.random_state, stratify=y_binary
        )
        
        # Scale features
        self.scaler = StandardScaler()
        X_train_scaled = self.scaler.fit_transform(X_train)
        X_test_scaled = self.scaler.transform(X_test)
        
        # Train individual models
        for name, model in self.models.items():
            if name == 'ensemble':
                continue
                
            self.logger.info(f"Training {name} model...")
            
            # Train model
            model.fit(X_train_scaled, y_train)
            
            # Evaluate
            y_pred = model.predict(X_test_scaled)
            accuracy = accuracy_score(y_test, y_pred)
            precision = precision_score(y_test, y_pred, zero_division=0)
            recall = recall_score(y_test, y_pred, zero_division=0)
            f1 = f1_score(y_test, y_pred, zero_division=0)
            
            self.logger.info(
                f"{name} - Accuracy: {accuracy:.3f}, "
                f"Precision: {precision:.3f}, "
                f"Recall: {recall:.3f}, "
                f"F1: {f1:.3f}"
            )
            
            # Store performance
            self.performance_metrics[name] = {
                'accuracy': accuracy,
                'precision': precision,
                'recall': recall,
                'f1': f1
            }
            
            # Extract feature importance
            if hasattr(model, 'feature_importances_'):
                importance = model.feature_importances_
                for i, col in enumerate(feature_columns):
                    if col not in self.feature_importance:
                        self.feature_importance[col] = 0
                    self.feature_importance[col] += importance[i] / len(self.models)
        
        # Train ensemble if exists
        if 'ensemble' in self.models:
            self.logger.info("Training ensemble model...")
            self.models['ensemble'].fit(X_train_scaled, y_train)
            
            # Evaluate ensemble
            y_pred = self.models['ensemble'].predict(X_test_scaled)
            accuracy = accuracy_score(y_test, y_pred)
            
            self.logger.info(f"Ensemble - Accuracy: {accuracy:.3f}")
            self.performance_metrics['ensemble'] = {'accuracy': accuracy}
        
        # Save models
        self._save_models()
        
        # Log top features
        top_features = sorted(
            self.feature_importance.items(), 
            key=lambda x: x[1], 
            reverse=True
        )[:10]
        self.logger.info("Top 10 important features:")
        for feature, importance in top_features:
            self.logger.info(f"  {feature}: {importance:.3f}")
    
    def predict(self, data: pd.DataFrame) -> Dict[str, Union[str, float]]:
        """Make trading signal prediction"""
        if not self.models or self.scaler is None:
            raise ValueError("Models not trained or loaded")
        
        # Engineer features
        features_df = self.engineer_features(data)
        
        # Select feature columns
        feature_columns = [col for col in features_df.columns if col not in [
            'open', 'high', 'low', 'close', 'volume', 'timestamp'
        ]]
        
        # Get latest features
        latest_features = features_df[feature_columns].iloc[-1:].values
        
        # Scale features
        latest_features_scaled = self.scaler.transform(latest_features)
        
        # Get ML predictions
        ml_predictions = {}
        ml_probabilities = {}
        
        for name, model in self.models.items():
            if name == 'ensemble':
                continue
                
            # Get prediction and probability
            pred = model.predict(latest_features_scaled)[0]
            
            if hasattr(model, 'predict_proba'):
                prob = model.predict_proba(latest_features_scaled)[0]
                ml_probabilities[name] = prob[1] if len(prob) > 1 else prob[0]
            else:
                ml_probabilities[name] = float(pred)
            
            ml_predictions[name] = pred
        
        # Get ensemble prediction if exists
        if 'ensemble' in self.models:
            ensemble_pred = self.models['ensemble'].predict(latest_features_scaled)[0]
            if hasattr(self.models['ensemble'], 'predict_proba'):
                ensemble_prob = self.models['ensemble'].predict_proba(latest_features_scaled)[0]
                ml_probability = ensemble_prob[1] if len(ensemble_prob) > 1 else ensemble_prob[0]
            else:
                ml_probability = float(ensemble_pred)
        else:
            # Average probabilities
            ml_probability = np.mean(list(ml_probabilities.values()))
        
        # Get rule-based signals
        rule_signals = self._get_rule_based_signals(features_df)
        
        # Combine ML and rule-based predictions
        final_signal, confidence = self._combine_signals(ml_probability, rule_signals)
        
        return {
            'signal': final_signal,
            'confidence': confidence,
            'ml_probability': ml_probability,
            'ml_predictions': ml_predictions,
            'rule_signals': rule_signals,
            'feature_values': {
                'rsi': features_df['rsi'].iloc[-1] if 'rsi' in features_df else None,
                'volume_ratio': features_df['volume_ratio'].iloc[-1],
                'price_position_20': features_df['price_position_20'].iloc[-1],
                'volatility_20': features_df['volatility_20'].iloc[-1]
            }
        }
    
    def _get_rule_based_signals(self, data: pd.DataFrame) -> Dict[str, float]:
        """Calculate rule-based trading signals"""
        signals = {}
        latest = data.iloc[-1]
        
        # Trend following signal
        trend_score = 0
        if 'sma_20' in data.columns and 'sma_50' in data.columns:
            if latest['sma_20'] > latest['sma_50']:
                trend_score += 0.5
            if latest['close'] > latest['sma_20']:
                trend_score += 0.5
        signals['trend_following'] = trend_score
        
        # Mean reversion signal
        mean_rev_score = 0.5  # Neutral
        if 'price_position_20' in data.columns:
            if latest['price_position_20'] < -0.02:  # Oversold
                mean_rev_score = 0.8
            elif latest['price_position_20'] > 0.02:  # Overbought
                mean_rev_score = 0.2
        signals['mean_reversion'] = mean_rev_score
        
        # Momentum signal
        momentum_score = 0.5
        if 'rsi' in data.columns:
            if 30 < latest['rsi'] < 70:
                momentum_score = 0.5 + (latest['rsi'] - 50) / 100
            elif latest['rsi'] <= 30:
                momentum_score = 0.7  # Oversold bounce
            else:
                momentum_score = 0.3  # Overbought
        signals['momentum'] = momentum_score
        
        # Volume signal
        volume_score = 0.5
        if 'volume_ratio' in data.columns:
            if latest['volume_ratio'] > 1.5:
                volume_score = 0.7
            elif latest['volume_ratio'] < 0.5:
                volume_score = 0.3
        signals['volume'] = volume_score
        
        # Volatility signal
        volatility_score = 0.5
        if 'volatility_20' in data.columns:
            avg_volatility = data['volatility_20'].rolling(50).mean().iloc[-1]
            if latest['volatility_20'] < avg_volatility * 0.8:
                volatility_score = 0.6  # Low volatility favors trading
            elif latest['volatility_20'] > avg_volatility * 1.5:
                volatility_score = 0.3  # High volatility is risky
        signals['volatility'] = volatility_score
        
        return signals
    
    def _combine_signals(self, ml_probability: float, 
                        rule_signals: Dict[str, float]) -> Tuple[str, float]:
        """Combine ML and rule-based signals into final decision"""
        # Add ML probability to signals
        all_signals = rule_signals.copy()
        all_signals['ml_prediction'] = ml_probability
        
        # Calculate weighted score
        weighted_score = sum(
            score * self.rule_weights.get(signal_type, 0.1)
            for signal_type, score in all_signals.items()
        )
        
        # Determine signal
        if weighted_score >= self.buy_threshold:
            signal = 'buy'
        elif weighted_score <= self.sell_threshold:
            signal = 'sell'
        else:
            signal = 'hold'
        
        # Calculate confidence
        confidence = abs(weighted_score - 0.5) * 2  # Convert to 0-1 scale
        
        # Boost confidence if all signals agree
        signal_agreement = np.std(list(all_signals.values()))
        if signal_agreement < 0.1:  # High agreement
            confidence = min(confidence * 1.2, 1.0)
        
        return signal, confidence
    
    def _save_models(self):
        """Save trained models and scaler"""
        # Save individual models
        for name, model in self.models.items():
            if name == 'ensemble':
                continue
            model_path = self.model_dir / f"{name}_model.joblib"
            joblib.dump(model, model_path)
        
        # Save scaler
        scaler_path = self.model_dir / "scaler.joblib"
        joblib.dump(self.scaler, scaler_path)
        
        # Save metadata
        metadata = {
            'performance_metrics': self.performance_metrics,
            'feature_importance': self.feature_importance,
            'rule_weights': self.rule_weights,
            'config': self.config
        }
        metadata_path = self.model_dir / "metadata.json"
        with open(metadata_path, 'w') as f:
            json.dump(metadata, f, indent=2)
        
        self.logger.info(f"Models saved to {self.model_dir}")
    
    def _load_models(self):
        """Load pre-trained models if they exist"""
        try:
            # Check if model directory exists
            if not self.model_dir.exists():
                return
            
            # Load individual models
            models_loaded = 0
            for name in ['lightgbm', 'xgboost', 'random_forest']:
                model_path = self.model_dir / f"{name}_model.joblib"
                if model_path.exists():
                    self.models[name] = joblib.load(model_path)
                    models_loaded += 1
            
            if models_loaded == 0:
                return
            
            # Load scaler
            scaler_path = self.model_dir / "scaler.joblib"
            if scaler_path.exists():
                self.scaler = joblib.load(scaler_path)
            
            # Load metadata
            metadata_path = self.model_dir / "metadata.json"
            if metadata_path.exists():
                with open(metadata_path, 'r') as f:
                    metadata = json.load(f)
                    self.performance_metrics = metadata.get('performance_metrics', {})
                    self.feature_importance = metadata.get('feature_importance', {})
                    self.rule_weights = metadata.get('rule_weights', self.rule_weights)
            
            # Re-create ensemble if multiple models loaded
            if len(self.models) > 1:
                self.models['ensemble'] = VotingClassifier(
                    estimators=list(self.models.items()),
                    voting=self.ensemble_method,
                    n_jobs=-1
                )
            
            self.logger.info(f"Loaded {models_loaded} pre-trained models")
            
        except Exception as e:
            self.logger.error(f"Error loading models: {e}")
            self.models = {}
            self._initialize_models()
