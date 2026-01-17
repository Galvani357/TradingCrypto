# Pour permettre l'import direct depuis le package
class LSTMHybridModel:
    pass
"""
LSTM Hybrid Model for price prediction and signal generation
Combines LSTM with traditional technical indicators for robust predictions
"""

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader
import numpy as np
import pandas as pd
from typing import Dict, List, Tuple, Optional
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split
import joblib
from pathlib import Path

from utils.logger import setup_logger


class PriceDataset(Dataset):
    """Custom dataset for price sequences"""
    
    def __init__(self, sequences: np.ndarray, targets: np.ndarray):
        self.sequences = torch.FloatTensor(sequences)
        self.targets = torch.FloatTensor(targets)
    
    def __len__(self):
        return len(self.sequences)
    
    def __getitem__(self, idx):
        return self.sequences[idx], self.targets[idx]


class LSTMNetwork(nn.Module):
    """LSTM network architecture for price prediction"""
    
    def __init__(self, input_size: int, hidden_size: int = 128, 
                 num_layers: int = 2, dropout: float = 0.2):
        super(LSTMNetwork, self).__init__()
        
        self.hidden_size = hidden_size
        self.num_layers = num_layers
        
        # LSTM layers
        self.lstm = nn.LSTM(
            input_size=input_size,
            hidden_size=hidden_size,
            num_layers=num_layers,
            dropout=dropout if num_layers > 1 else 0,
            batch_first=True
        )
        
        # Attention mechanism
        self.attention = nn.Sequential(
            nn.Linear(hidden_size, hidden_size // 2),
            nn.Tanh(),
            nn.Linear(hidden_size // 2, 1)
        )
        
        # Fully connected layers
        self.fc1 = nn.Linear(hidden_size, hidden_size // 2)
        self.dropout = nn.Dropout(dropout)
        self.fc2 = nn.Linear(hidden_size // 2, hidden_size // 4)
        self.fc3 = nn.Linear(hidden_size // 4, 3)  # 3 outputs: price_change, volatility, direction
        
        # Activation functions
        self.relu = nn.ReLU()
        self.tanh = nn.Tanh()
        
    def forward(self, x):
        # LSTM forward pass
        lstm_out, (hidden, cell) = self.lstm(x)
        
        # Apply attention
        attention_weights = torch.softmax(self.attention(lstm_out), dim=1)
        context = torch.sum(attention_weights * lstm_out, dim=1)
        
        # Fully connected layers
        out = self.relu(self.fc1(context))
        out = self.dropout(out)
        out = self.relu(self.fc2(out))
        out = self.fc3(out)
        
        # Split outputs
        price_change = self.tanh(out[:, 0:1])  # Normalized price change
        volatility = torch.sigmoid(out[:, 1:2])  # Volatility (0-1)
        direction = torch.sigmoid(out[:, 2:3])  # Direction probability
        
        return price_change, volatility, direction


class LSTMHybridModel:
    """
    Hybrid model combining LSTM predictions with technical indicators
    for robust short-term price predictions
    """
    
    def __init__(self, config: Dict):
        self.logger = setup_logger("LSTMHybridModel")
        self.config = config
        
        # Model parameters
        self.sequence_length = config.get('sequence_length', 60)
        self.prediction_horizon = config.get('prediction_horizon', 5)
        self.input_features = config.get('input_features', [
            'open', 'high', 'low', 'close', 'volume',
            'rsi', 'macd', 'bb_upper', 'bb_lower', 'atr'
        ])
        
        # Network parameters
        self.hidden_size = config.get('hidden_size', 128)
        self.num_layers = config.get('num_layers', 2)
        self.dropout = config.get('dropout', 0.2)
        self.learning_rate = config.get('learning_rate', 0.001)
        self.batch_size = config.get('batch_size', 32)
        self.epochs = config.get('epochs', 50)
        
        # Model components
        self.model: Optional[LSTMNetwork] = None
        self.scaler: Optional[StandardScaler] = None
        self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        
        # Model paths
        self.model_path = Path(config.get('model_path', './models/lstm_hybrid.pth'))
        self.scaler_path = Path(config.get('scaler_path', './models/scaler.joblib'))
        
        # Performance tracking
        self.training_history: Dict[str, List[float]] = {
            'train_loss': [],
            'val_loss': [],
            'accuracy': []
        }
        
        # Initialize model if exists
        self._load_model()
    
    def prepare_features(self, data: pd.DataFrame) -> pd.DataFrame:
        """Prepare technical indicator features"""
        df = data.copy()
        
        # Price features
        df['returns'] = df['close'].pct_change()
        df['log_returns'] = np.log(df['close'] / df['close'].shift(1))
        df['high_low_ratio'] = df['high'] / df['low']
        df['close_open_ratio'] = df['close'] / df['open']
        
        # Volume features
        df['volume_sma'] = df['volume'].rolling(window=20).mean()
        df['volume_ratio'] = df['volume'] / df['volume_sma']
        
        # Volatility features
        df['volatility'] = df['returns'].rolling(window=20).std()
        
        # Technical indicators (assuming they're already calculated)
        # RSI, MACD, Bollinger Bands, ATR should be in the dataframe
        
        # Forward fill and drop NaN
        df = df.ffill().bfill()
        df = df.dropna()
        
        return df
    
    def create_sequences(self, data: pd.DataFrame) -> Tuple[np.ndarray, np.ndarray]:
        """Create sequences for LSTM training"""
        features = self.prepare_features(data)
        
        # Select only the required features
        feature_columns = [col for col in self.input_features if col in features.columns]
        feature_data = features[feature_columns].values
        
        # Create sequences
        sequences = []
        targets = []
        
        for i in range(len(feature_data) - self.sequence_length - self.prediction_horizon):
            # Input sequence
            seq = feature_data[i:i + self.sequence_length]
            sequences.append(seq)
            
            # Target: price change, volatility, and direction
            future_prices = features['close'].iloc[
                i + self.sequence_length:i + self.sequence_length + self.prediction_horizon
            ]
            current_price = features['close'].iloc[i + self.sequence_length - 1]
            
            # Calculate targets
            price_change = (future_prices.mean() - current_price) / current_price
            volatility = future_prices.pct_change().std()
            direction = 1.0 if price_change > 0 else 0.0
            
            targets.append([price_change, volatility, direction])
        
        return np.array(sequences), np.array(targets)
    
    def train(self, training_data: pd.DataFrame, validation_split: float = 0.2):
        """Train the LSTM model"""
        self.logger.info("Starting LSTM model training...")
        
        # Prepare data
        X, y = self.create_sequences(training_data)
        
        # Split data
        X_train, X_val, y_train, y_val = train_test_split(
            X, y, test_size=validation_split, shuffle=False
        )
        
        # Scale features
        self.scaler = StandardScaler()
        X_train_scaled = self.scaler.fit_transform(
            X_train.reshape(-1, X_train.shape[-1])
        ).reshape(X_train.shape)
        X_val_scaled = self.scaler.transform(
            X_val.reshape(-1, X_val.shape[-1])
        ).reshape(X_val.shape)
        
        # Create datasets
        train_dataset = PriceDataset(X_train_scaled, y_train)
        val_dataset = PriceDataset(X_val_scaled, y_val)
        
        train_loader = DataLoader(
            train_dataset, batch_size=self.batch_size, shuffle=True
        )
        val_loader = DataLoader(
            val_dataset, batch_size=self.batch_size, shuffle=False
        )
        
        # Initialize model
        input_size = X_train.shape[-1]
        self.model = LSTMNetwork(
            input_size=input_size,
            hidden_size=self.hidden_size,
            num_layers=self.num_layers,
            dropout=self.dropout
        ).to(self.device)
        
        # Loss functions
        mse_loss = nn.MSELoss()
        bce_loss = nn.BCELoss()
        
        # Optimizer with weight decay
        optimizer = optim.Adam(
            self.model.parameters(),
            lr=self.learning_rate,
            weight_decay=1e-5
        )
        
        # Learning rate scheduler
        scheduler = optim.lr_scheduler.ReduceLROnPlateau(
            optimizer, mode='min', patience=5, factor=0.5
        )
        
        # Training loop
        best_val_loss = float('inf')
        patience_counter = 0
        max_patience = 10
        
        for epoch in range(self.epochs):
            # Training phase
            self.model.train()
            train_loss = 0.0
            train_accuracy = 0.0
            
            for batch_X, batch_y in train_loader:
                batch_X, batch_y = batch_X.to(self.device), batch_y.to(self.device)
                
                optimizer.zero_grad()
                
                # Forward pass
                price_pred, vol_pred, dir_pred = self.model(batch_X)
                
                # Calculate losses
                price_loss = mse_loss(price_pred, batch_y[:, 0:1])
                vol_loss = mse_loss(vol_pred, batch_y[:, 1:2])
                dir_loss = bce_loss(dir_pred, batch_y[:, 2:3])
                
                # Combined loss
                total_loss = price_loss + 0.5 * vol_loss + 0.5 * dir_loss
                
                # Backward pass
                total_loss.backward()
                torch.nn.utils.clip_grad_norm_(self.model.parameters(), max_norm=1.0)
                optimizer.step()
                
                train_loss += total_loss.item()
                
                # Calculate accuracy for direction prediction
                predicted_direction = (dir_pred > 0.5).float()
                train_accuracy += (predicted_direction == batch_y[:, 2:3]).float().mean()
            
            # Validation phase
            self.model.eval()
            val_loss = 0.0
            val_accuracy = 0.0
            
            with torch.no_grad():
                for batch_X, batch_y in val_loader:
                    batch_X, batch_y = batch_X.to(self.device), batch_y.to(self.device)
                    
                    price_pred, vol_pred, dir_pred = self.model(batch_X)
                    
                    price_loss = mse_loss(price_pred, batch_y[:, 0:1])
                    vol_loss = mse_loss(vol_pred, batch_y[:, 1:2])
                    dir_loss = bce_loss(dir_pred, batch_y[:, 2:3])
                    
                    total_loss = price_loss + 0.5 * vol_loss + 0.5 * dir_loss
                    val_loss += total_loss.item()
                    
                    predicted_direction = (dir_pred > 0.5).float()
                    val_accuracy += (predicted_direction == batch_y[:, 2:3]).float().mean()
            
            # Calculate epoch metrics
            avg_train_loss = train_loss / len(train_loader)
            avg_val_loss = val_loss / len(val_loader)
            avg_train_acc = train_accuracy / len(train_loader)
            avg_val_acc = val_accuracy / len(val_loader)
            
            # Update learning rate
            scheduler.step(avg_val_loss)
            
            # Save training history
            self.training_history['train_loss'].append(avg_train_loss)
            self.training_history['val_loss'].append(avg_val_loss)
            self.training_history['accuracy'].append(avg_val_acc.item())
            
            # Early stopping
            if avg_val_loss < best_val_loss:
                best_val_loss = avg_val_loss
                patience_counter = 0
                self._save_model()
            else:
                patience_counter += 1
            
            if patience_counter >= max_patience:
                self.logger.info(f"Early stopping at epoch {epoch}")
                break
            
            # Log progress
            if epoch % 5 == 0:
                self.logger.info(
                    f"Epoch {epoch}/{self.epochs} - "
                    f"Train Loss: {avg_train_loss:.4f}, "
                    f"Val Loss: {avg_val_loss:.4f}, "
                    f"Val Accuracy: {avg_val_acc:.2%}"
                )
        
        self.logger.info("Training completed!")
    
    def predict(self, data: pd.DataFrame) -> Dict[str, float]:
        """Make predictions on new data"""
        if self.model is None or self.scaler is None:
            raise ValueError("Model not trained or loaded")
        
        self.model.eval()
        
        # Prepare features
        features = self.prepare_features(data)
        feature_columns = [col for col in self.input_features if col in features.columns]
        feature_data = features[feature_columns].values
        
        # Create sequence
        if len(feature_data) < self.sequence_length:
            raise ValueError(f"Need at least {self.sequence_length} data points")
        
        sequence = feature_data[-self.sequence_length:]
        sequence_scaled = self.scaler.transform(
            sequence.reshape(-1, sequence.shape[-1])
        ).reshape(1, *sequence.shape)
        
        # Convert to tensor
        X = torch.FloatTensor(sequence_scaled).to(self.device)
        
        # Make prediction
        with torch.no_grad():
            price_pred, vol_pred, dir_pred = self.model(X)
        
        # Convert predictions to numpy
        price_change = price_pred.cpu().numpy()[0, 0]
        volatility = vol_pred.cpu().numpy()[0, 0]
        direction_prob = dir_pred.cpu().numpy()[0, 0]
        
        # Calculate confidence based on prediction consistency
        confidence = self._calculate_confidence(price_change, volatility, direction_prob)
        
        return {
            'price_change_percent': float(price_change * 100),
            'expected_volatility': float(volatility),
            'direction_probability': float(direction_prob),
            'signal': 'long' if direction_prob > 0.6 else 'short' if direction_prob < 0.4 else 'neutral',
            'confidence': float(confidence)
        }
    
    def _calculate_confidence(self, price_change: float, volatility: float, 
                            direction_prob: float) -> float:
        """Calculate prediction confidence"""
        # Base confidence on direction probability strength
        prob_confidence = abs(direction_prob - 0.5) * 2
        
        # Adjust for volatility (lower volatility = higher confidence)
        vol_factor = 1 - min(volatility, 0.5)
        
        # Adjust for price change magnitude
        price_factor = min(abs(price_change) * 10, 1.0)
        
        # Combined confidence
        confidence = (prob_confidence * 0.5 + vol_factor * 0.3 + price_factor * 0.2)
        
        return min(max(confidence, 0.0), 1.0)
    
    def _save_model(self):
        """Save model and scaler"""
        self.model_path.parent.mkdir(parents=True, exist_ok=True)
        
        # Save model state
        torch.save({
            'model_state_dict': self.model.state_dict(),
            'config': self.config,
            'training_history': self.training_history
        }, self.model_path)
        
        # Save scaler
        joblib.dump(self.scaler, self.scaler_path)
        
        self.logger.info(f"Model saved to {self.model_path}")
    
    def _load_model(self):
        """Load pre-trained model if exists"""
        if self.model_path.exists() and self.scaler_path.exists():
            try:
                # Load model
                checkpoint = torch.load(self.model_path, map_location=self.device)
                
                # Initialize model architecture
                input_size = len(self.input_features)
                self.model = LSTMNetwork(
                    input_size=input_size,
                    hidden_size=self.hidden_size,
                    num_layers=self.num_layers,
                    dropout=self.dropout
                ).to(self.device)
                
                # Load weights
                self.model.load_state_dict(checkpoint['model_state_dict'])
                self.training_history = checkpoint.get('training_history', {})
                
                # Load scaler
                self.scaler = joblib.load(self.scaler_path)
                
                self.logger.info("Pre-trained model loaded successfully")
            except Exception as e:
                self.logger.error(f"Error loading model: {e}")
                self.model = None
                self.scaler = None
