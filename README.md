# Machine Learning - Système de Recommandation & Optimisation de Prévisions

## 1. Système de Recommandation Netflix-Style (Collaborative Filtering)

### Architecture / Stack
- **Langage**: Python
- **Framework Big Data**: PySpark
- **Base de données**: SQL Server (JDBC)
- **Librairies ML**: scikit-learn, scipy
- **Matrices**: CSR (Compressed Sparse Row), LIL (List of Lists)
- **Métriques**: Cosine Similarity
- **Logging**: Module logging Python personnalisé
- **Environnement**: dotenv pour la configuration

### Travail technique détaillé
- Développement d'un système de recommandation basé sur la similarité cosinus entre produits
- Implémentation d'une architecture multi-verticale (segmentation par secteur d'activité)
- Optimisation mémoire avec traitement par chunks pour matrices de grande dimension
- Création d'un pipeline ETL complet avec PySpark pour extraction depuis SQL Server
- Construction de matrices user-product sparse pour optimiser l'espace mémoire
- Calcul de similarité item-to-item avec seuillage configurable
- Système de mapping utilisateur-vertical pour recommandations contextualisées
- Génération de recommandations par batch avec barre de progression (tqdm)
- Enrichissement des résultats avec métadonnées (CompanyName, Vertical)
- Gestion robuste des erreurs et logging détaillé à chaque étape

### Résultat / livrable
- Système de recommandation produits personnalisé par vertical
- Pipeline automatisé de génération de recommandations pour tous les utilisateurs
- Fichier CSV de recommandations avec scores de confiance
- Architecture scalable supportant des millions d'interactions
- Documentation technique complète avec logs structurés

---

## 2. Optimisation d'Hyperparamètres Prophet (Time Series Forecasting)

### Architecture / Stack
- **Langage**: Python
- **Framework ML**: Prophet (Facebook)
- **Optimisation**: Mango (Bayesian Optimization)
- **Librairies**: pandas, numpy, scipy, sklearn
- **Métriques**: RMSE, MAE
- **Parallélisation**: Scheduler Mango (n_jobs=4)
- **Visualisation**: matplotlib

### Travail technique détaillé
- Développement d'un pipeline d'optimisation d'hyperparamètres pour prévisions de ventes
- Implémentation d'une fonction objective combinant RMSE (70%) et MAE (30%)
- Définition d'un espace de recherche optimisé pour données mensuelles
- Agrégation multi-niveaux des données (Pays, Catégorie, Société, Date)
- Traitement parallélisé avec 4 workers pour accélérer l'optimisation
- Validation croisée temporelle (80% train / 20% validation)
- Optimisation bayésienne avec Mango Tuner (15 itérations par combinaison)
- Gestion des cas limites (données insuffisantes, valeurs infinies)
- Sauvegarde des résultats en JSON avec paramètres optimaux par segment
- Nettoyage mémoire explicite pour éviter les fuites lors du traitement par lots

### Résultat / livrable
- Modèles Prophet optimisés par combinaison Pays/Catégorie/Client
- Fichier JSON contenant les meilleurs hyperparamètres pour chaque segment
- Réduction significative des erreurs de prévision (RMSE/MAE)
- Pipeline reproductible pour re-tuning périodique
- Documentation des paramètres optimaux pour chaque vertical métier

---

## 3. Prévisions de Ventes avec Prophet (Production Pipeline)

### Architecture / Stack
- **Langage**: Python
- **Framework ML**: Prophet (Facebook)
- **Backend**: CmdStanPy
- **Librairies**: pandas, numpy, matplotlib
- **Validation**: Cross-validation Prophet (diagnostics)
- **Métriques**: RMSE, MAE, MAPE, MDAPE, SMAPE
- **Fréquence**: Prévisions hebdomadaires (Weekly)
- **Format données**: Parquet

### Travail technique détaillé
- Développement d'un pipeline de production pour prévisions de ventes multi-segments
- Chargement et préparation de données depuis fichiers Parquet (192K+ lignes)
- Agrégation temporelle par semaine (période hebdomadaire) pour optimiser les performances
- Intégration des hyperparamètres optimaux depuis fichier JSON (résultats du tuning)
- Fonction de traitement et validation des paramètres Prophet
- Ajout de saisonnalité personnalisée (quarterly avec Fourier order=5)
- Génération de prévisions à 13 semaines pour chaque combinaison Pays/Catégorie/Société
- Visualisation automatique des prévisions vs données réelles pour chaque segment
- Validation croisée avec fenêtre glissante (initial=365 jours, horizon=90 jours)
- Calcul de métriques de performance complètes (MSE, RMSE, MAE, MAPE, SMAPE)
- Export des résultats avec colonnes Actual et Predicted pour analyse post-traitement

### Résultat / livrable
- Pipeline de production automatisé pour prévisions hebdomadaires
- Fichier CSV de prévisions avec données réelles et prédites par segment
- Graphiques de visualisation pour chaque combinaison Pays/Catégorie/Client
- Rapport de validation croisée avec métriques de performance détaillées
- Système de fallback avec paramètres par défaut si optimisation non disponible
- Architecture scalable traitant 20+ segments simultanément

---

## Structure du Projet
```
MACHINE LEARNING/
├── recommendation_netflix_algo.py                      # Système de recommandation
├── prophet_tuning_fixed_for_low_process.py             # Optimisation hyperparamètres
├── final_modèle_tuning_new_cat_cust.ipynb              # Pipeline prévisions production
├── src/
│   └── logger_config.py                                # Configuration logging
├── jars/
│   └── mssql-jdbc-7.2.2.jre8.jar                      # Driver JDBC SQL Server
├── .env                                                # Variables d'environnement
├── prophet_optimization_results_with_category_and_customer.json  # Paramètres optimaux
└── README.md                                           # Documentation
```

## Utilisation

### 1. Système de Recommandation
```python
recommender = CosineRecommender(similarity_threshold=0.5, chunk_size=1000)
recommender.fit()
recommender.batch_recommend("cosine_recommendations.csv")
```

### 2. Optimisation Hyperparamètres Prophet
```bash
python prophet_tuning_fixed_for_low_process.py
```

### 3. Pipeline de Prévisions Production
```python
# Exécuter le notebook Jupyter
jupyter notebook final_modèle_tuning_new_cat_cust.ipynb
# Ou convertir en script Python et exécuter
```

## Configuration Requise
- Python 3.8+
- PySpark 3.x
- SQL Server avec driver JDBC
- Mémoire recommandée: 8GB+ (Spark driver & executor)
- Processeur: Multi-core recommandé pour parallélisation
