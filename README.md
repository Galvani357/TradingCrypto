# 🚀 Crypto Trading Bot

Un bot de trading algorithmique modulaire et performant pour les cryptomonnaies, avec architecture événementielle, stratégies IA interchangeables et gestion des risques dynamique.

## 📋 Table des matières
- [Objectifs](#objectifs)
- [Fonctionnalités](#fonctionnalités)
- [Installation](#installation)
- [Configuration](#configuration)
- [Usage](#usage)
- [Stratégies](#stratégies)
- [Architecture](#architecture)
- [Performance](#performance)
- [Tests](#tests)
- [Contribution](#contribution)

## 🎯 Objectifs

Ce bot est conçu pour :
- Trader automatiquement sur Binance, Coinbase et Bitget
- Détecter les opportunités sur les cryptos volatiles (shitcoins, memecoins)
- Gérer le risque de manière dynamique et intelligente
- Fournir une interface dashboard complète pour le monitoring
- Optimiser les performances sur du matériel limité (i7-7500U, 8GB RAM)

## ✨ Fonctionnalités

### Trading Core
- ✅ Architecture événementielle avec message bus pub/sub
- ✅ Support multi-exchanges (Binance, Coinbase, Bitget)
- ✅ WebSocket multiplexé pour données temps réel
- ✅ Gestion d'ordres avec validation automatique

### Stratégies Avancées
- 🧠 **Advanced Pump Detection** - Détection précoce des pumps
- 📊 **Dynamic Support/Resistance** - Niveaux dynamiques avec Bollinger
- ⚡ **Scalping Adaptatif** - Scalping 5min avec ATR dynamique
- 📈 **Mean Reversion** - Retour à la moyenne avec EMA/RSI
- 🚀 **Breakout Volatility** - Cassures avec Donchian/ADX
- 🤖 **Modèles IA** - LSTM hybride pour prédictions court-terme

### Gestion des Risques
- 🛡️ Stop-loss dynamiques basés sur l'ATR
- 📍 Trailing stop intelligent adaptatif
- 💰 Position sizing selon volatilité
- 🚫 Filtres anti-faux signaux
- 🚨 Arrêt d'urgence automatique

### Dashboard
- 📊 Vue d'ensemble temps réel
- 📈 Graphiques interactifs
- ⚙️ Configuration dynamique des stratégies
- 📝 Logs détaillés avec filtrage
- 💼 Gestion des positions ouvertes
- ⚡ Performance Technique (Latence traitement, Usage RAM, CPU, Uptime...)
- ⚡ Performance Trading (Drawdown, Ratio Sharpe, Win rate, ROI...)

## 🛠️ Installation

### Prérequis
- Python 3.10+ (recommandé: 3.12)
- TA-Lib (bibliothèque C pour indicateurs techniques)
- 8GB RAM minimum
- Windows/Linux/MacOS

### Installation rapide

```bash
# Cloner le repository
git clone https://github.com/your-username/crypto-trading-bot.git
cd crypto-trading-bot

# Créer un environnement virtuel
python -m venv venv

# Activer l'environnement
# Windows
venv\Scripts\activate
# Linux/Mac
source venv/bin/activate

# Installer les dépendances
pip install -r requirements.txt

# Installer TA-Lib (Windows)
# Télécharger le wheel depuis https://www.lfd.uci.edu/~gohlke/pythonlibs/#ta-lib
pip install TA_Lib-0.4.28-cp312-cp312-win_amd64.whl
```

## ⚙️ Configuration

1. **Copier le fichier d'environnement**
```bash
cp .env.example .env
```

2. **Configurer les clés API** dans `.env`
```env
BINANCE_API_KEY=your_key_here
BINANCE_SECRET_KEY=your_secret_here
```

3. **Ajuster les paramètres** dans `config/settings.py`
- Timeframes de trading
- Paires crypto à surveiller
- Limites de risque

## 🚀 Usage

### Mode Paper Trading (Recommandé pour débuter)

### Mode Backtesting

### Mode Live Trading (Utiliser avec prudence!)

## 📊 Stratégies

### 1. Advanced Pump Detection
- Détecte les volumes anormaux en temps réel
- Analyse multi-timeframes (1m, 5m, 15m)
- Filtrage par momentum et liquidité

### 2. Dynamic Support/Resistance
- Calcul adaptatif des niveaux S/R
- Intégration Bollinger Bands squeeze
- Confirmation par volume profile

### 3. Scalping Adaptatif
- Timeframe optimisé 5min
- Take profit dynamique basé sur ATR
- Gestion du spread et slippage

### 4. Mean Reversion
- Identification des extrêmes de volatilité
- Entrées sur divergences RSI
- Sorties progressives optimisées

### 5. Breakout Volatility
- Détection des cassures Donchian
- Filtrage ADX pour tendances fortes
- Volume profile pour confirmation

## 🏗️ Architecture

```
┌─────────────────┐     ┌──────────────────┐
│   WebSocket     │────▶│  Message Bus     │
│   Data Feed     │     │  (Event-Driven)  │
└─────────────────┘     └────────┬─────────┘
                                 │
        ┌────────────────────────┼────────────────────────┐
        │                        │                        │
┌───────▼────────┐     ┌────────▼────────┐     ┌────────▼────────┐
│Strategy Manager│     │  Risk Manager   │     │ Order Executor  │
│                │     │                 │     │                 │
└────────────────┘     └─────────────────┘     └─────────────────┘
```

## ⚡ Performance

### Benchmarks cibles
- **Latence**: < 5 secondes par tick
- **RAM**: < 5GB utilisation maximale  
- **CPU**: < 60% sur 4 threads
- **Uptime**: > 99.5% sur 24h

### Optimisations
- WebSocket multiplexé pour réduire la latence
- Cache des indicateurs techniques
- Calculs vectorisés avec NumPy/Numba
- Parallélisation des stratégies indépendantes

## 🧪 Tests

### Lancer les tests unitaires
```bash
pytest tests/ -v
```

### Tests de performance
```bash
python -m pytest tests/test_performance.py --benchmark
```

### Coverage
```bash
pytest --cov=. --cov-report=html
```

## 🤝 Contribution

Les contributions sont les bienvenues ! Merci de :
1. Fork le projet
2. Créer une branche (`git checkout -b feature/AmazingFeature`)
3. Commit les changements (`git commit -m 'Add AmazingFeature'`)
4. Push la branche (`git push origin feature/AmazingFeature`)
5. Ouvrir une Pull Request

## ⚠️ Disclaimer

**IMPORTANT**: Le trading de cryptomonnaies comporte des risques significatifs. Ce bot est fourni à titre éducatif et expérimental. Les développeurs ne sont pas responsables des pertes financières. Toujours tester en paper trading avant d'utiliser de l'argent réel.

## 📄 License

Ce projet est sous licence MIT. Voir [LICENSE](LICENSE) pour plus de détails.

---

🚀 **Happy Trading!** 🚀
