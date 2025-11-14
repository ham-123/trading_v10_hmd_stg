# Trading Bot Volatility 10 - Deriv Platform

Bot de trading algorithmique automatisé pour les options binaires sur l'indice synthétique Volatility 10 (R_10) de la plateforme Deriv, alimenté par l'intelligence artificielle.

## 📋 Description

Ce projet est un système de trading automatisé sophistiqué qui combine l'analyse technique classique avec des modèles de deep learning (LSTM) pour prédire les mouvements de prix et exécuter des trades sur la plateforme Deriv. Le bot est conçu pour trader l'indice Volatility 10, un instrument synthétique avec une volatilité fixe.

### Caractéristiques Principales

- **Intelligence Artificielle** : Modèle LSTM (Long Short-Term Memory) pour la prédiction des prix
- **Analyse Technique Complète** : Indicateurs multiples (SMA, EMA, RSI, MACD, Bollinger Bands)
- **Gestion des Risques** : Contrôle strict du capital, stop-loss automatiques, limites de drawdown
- **Multi-Timeframe** : Analyse sur plusieurs échelles de temps
- **Détection de Régime de Marché** : Adaptation aux conditions de marché (tendance, latéral, volatil)
- **Monitoring en Temps Réel** : Logs détaillés, alertes Telegram, dashboard (en développement)

## 🏗️ Architecture

```
trading_v10_hmd_stg/
├── ai_model/           # Modèles LSTM de prédiction de prix
│   ├── lstm_model.py   # Architecture du réseau neuronal
│   ├── model_trainer.py # Pipeline d'entraînement
│   └── model_predictor.py # Prédictions en temps réel
├── analysis/           # Analyse technique et signaux
│   ├── technical_indicators.py # Indicateurs techniques
│   ├── pattern_recognition.py  # Détection de patterns
│   └── signal_generator.py     # Génération de signaux
├── config/             # Configuration et gestion des secrets
│   ├── settings.py     # Paramètres centralisés
│   └── secrets_manager.py # Chiffrement des clés API
├── data/               # Collecte et stockage des données
│   ├── database_manager.py # Gestion PostgreSQL/SQLite
│   ├── data_collector.py   # Collecte via WebSocket Deriv
│   └── data_preprocessor.py # Nettoyage et normalisation
├── trading/            # Logique de trading principale
│   ├── decision_engine.py # Moteur de décision
│   ├── risk_manager.py    # Gestion des risques
│   └── order_executor.py  # Exécution des ordres
├── monitoring/         # Surveillance et alertes
│   ├── logger.py       # Système de logs
│   ├── dashboard.py    # Interface de monitoring
│   └── alerts.py       # Notifications Telegram/Email
└── test/               # Tests et backtesting
    └── backtest_engine.py # Moteur de backtesting
```

## 🚀 Installation

### Prérequis

- Python 3.8+
- PostgreSQL (recommandé) ou SQLite
- Redis (optionnel, pour le cache)
- Compte Deriv avec accès API

### Configuration

1. Cloner le repository :
```bash
git clone <repository-url>
cd trading_v10_hmd_stg
```

2. Installer les dépendances :
```bash
pip install -r requirements.txt
```

3. Configurer les variables d'environnement :
```bash
cp .env.example .env
# Éditer .env avec vos paramètres
```

4. Configuration minimale requise dans `.env` :
```env
# API Deriv
DERIV_APP_ID=votre_app_id
DERIV_API_TOKEN=votre_token_api

# Base de données
DATABASE_URL=postgresql://user:password@localhost:5432/trading_bot

# Clé de chiffrement
MASTER_ENCRYPTION_KEY=votre_cle_securisee

# Mode de trading
TRADING_MODE=paper  # paper, live, ou backtest
```

## ⚙️ Paramètres de Trading

Configuration par défaut (modifiable dans `.env`) :

- **Symbole** : R_10 (Volatility 10 Index)
- **Timeframe** : 1 minute
- **Capital par trade** : 2% du capital total
- **Stop Loss** : 15 pips
- **Take Profit** : Ratio 1:2 (30 pips)
- **Trades maximum/jour** : 20
- **Drawdown maximum** : 10%

## 🎯 Utilisation

### Mode Paper Trading (Simulation)
```bash
# Dans .env, définir : TRADING_MODE=paper
python main.py
```

### Mode Live Trading
```bash
# Dans .env, définir : TRADING_MODE=live
python main.py
```

### Backtesting
```bash
# Dans .env, définir : TRADING_MODE=backtest
python main.py
```

## 🤖 Modèle d'IA

Le bot utilise un réseau LSTM (Long Short-Term Memory) pour prédire les mouvements de prix :

- **Architecture** : Multi-couches avec dropout et mécanismes d'attention
- **Features** : Indicateurs techniques, action des prix, analyse du volume
- **Entraînement** : Ré-entraînement automatique toutes les 24h (configurable)
- **Validation** : Métriques de performance et scores de confiance

## 📊 Gestion des Risques

Le système intègre plusieurs niveaux de protection :

1. **Position Sizing** : Calcul automatique basé sur le capital et le risque
2. **Stop-Loss Dynamiques** : Ajustement selon la volatilité
3. **Limites de Drawdown** : Arrêt automatique en cas de pertes importantes
4. **Validation des Trades** : Vérification multi-critères avant exécution
5. **Circuit Breaker** : Pause automatique en cas de conditions anormales

## 🔐 Sécurité

- Chiffrement des clés API avec master key
- Gestion sécurisée des secrets via `secrets_manager`
- Variables d'environnement pour les données sensibles
- Séparation des modes paper/live pour éviter les erreurs

## 📈 Monitoring

- **Logs détaillés** : Toutes les opérations sont journalisées
- **Dashboard** : Interface de visualisation en temps réel (en développement)
- **Alertes Telegram** : Notifications pour les trades et événements importants
- **Métriques de performance** : Suivi des profits, win rate, drawdown, etc.

## 🧪 Tests

```bash
# Exécuter les tests unitaires
python -m pytest test/

# Backtesting sur données historiques
python test/backtest_engine.py
```

## 📝 Statistiques du Projet

- **Lignes de code** : ~15,000+ lignes Python
- **Fichiers** : 25+ modules Python
- **Architecture** : Modulaire avec séparation des responsabilités

## ⚠️ Avertissements

- **Risque financier** : Le trading comporte des risques de perte en capital
- **Tests recommandés** : Toujours tester en mode paper avant le mode live
- **Surveillance** : Monitorer régulièrement les performances du bot
- **Responsabilité** : L'utilisateur est seul responsable des pertes éventuelles

## 🤝 Contribution

Ce projet est en développement actif. Les contributions sont les bienvenues.

## 📄 Licence

[À définir]

## 👤 Auteur

HAMID TCHEMOKO - Trading Bot Development

---

**Note** : Ce bot est un outil d'aide à la décision. Il ne garantit pas de profits et doit être utilisé avec prudence et une bonne compréhension des risques du trading.
