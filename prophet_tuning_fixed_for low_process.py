import pandas as pd
import numpy as np
from prophet import Prophet
from scipy.stats import uniform
from mango import scheduler
from mango.tuner import Tuner
import matplotlib.pyplot as plt
from sklearn.metrics import mean_absolute_error, mean_squared_error
import warnings
warnings.filterwarnings('ignore')

# Chargement et préparation des données
df = pd.read_parquet('/srv/BI/TM/00_AI/04-Sales_Predictions/models/Prophet/query_full_with_predictions_PEP_RF_top4_GLOBAL.parquet')


df = df.rename(columns={'categorie_predite_IA': 'Categorie_predite'})


df

df = df.loc[:, ["OrderDate", "Country", "Categorie_predite", "Society", "Qty", "Amount"]]
df['OrderDate'] = pd.to_datetime(df['OrderDate'])

# Agrégation des données
aggregated_data = df.groupby(['OrderDate', 'Country', 'Categorie_predite', 'Society']).sum().reset_index()
aggregated_data['Month'] = aggregated_data['OrderDate'].dt.to_period('M').dt.to_timestamp()
aggregated_data = (
    aggregated_data
        .groupby(['Categorie_predite', 'Month', 'Country', 'Society'])[['Qty', 'Amount']]
        .sum()
        .reset_index()
)

aggregated_data = aggregated_data.rename(columns={'Categorie_predite': 'Category'})
aggregated_data


# Définition de l'espace des paramètres avec moins de combinaisons
param_space = dict(
    growth=['linear'],  # Simplifié à linear uniquement
    n_changepoints=range(10, 40, 10),  # Moins de points de changement à tester
    changepoint_range=uniform(0.5, 0.5),
    yearly_seasonality=[True],  # Fixé à True
    weekly_seasonality=[False],  # Fixé à False car données mensuelles
    daily_seasonality=[False],  # Fixé à False car données mensuelles
    seasonality_mode=['multiplicative'],  # Fixé au mode le plus approprié pour les données de ventes
    seasonality_prior_scale=uniform(5.0, 15.0),
    changepoint_prior_scale=uniform(0.0, 0.5),
    interval_width=uniform(0.01, 0.98),
    uncertainty_samples=[1000]  # Valeur unique raisonnable
)

def train_prophet_model(params, train_data):
    """
    Entraîne un modèle Prophet avec les paramètres spécifiés
    """
    # Assurons-nous que interval_width est entre 0 et 1
    interval_width = min(max(params['interval_width'], 0.01), 0.99)
    
    model = Prophet(
        growth=params['growth'],
        n_changepoints=params['n_changepoints'],
        changepoint_range=params['changepoint_range'],
        yearly_seasonality=params['yearly_seasonality'],
        weekly_seasonality=params['weekly_seasonality'],
        daily_seasonality=params['daily_seasonality'],
        seasonality_mode=params['seasonality_mode'],
        seasonality_prior_scale=params['seasonality_prior_scale'],
        changepoint_prior_scale=params['changepoint_prior_scale'],
        interval_width=interval_width
    )
    
    model.fit(train_data)
    return model

train_data_global = None
val_data_global = None

@scheduler.parallel(n_jobs=4)  # Réduit le nombre de jobs parallèles
def objective_function(growth, n_changepoints, changepoint_range, yearly_seasonality,
                      weekly_seasonality, daily_seasonality, seasonality_mode,
                      seasonality_prior_scale, changepoint_prior_scale,
                      interval_width, uncertainty_samples):
    """
    Fonction objective pour l'optimisation des hyperparamètres
    """
    try:
        params = {
            'growth': growth,
            'n_changepoints': n_changepoints,
            'changepoint_range': changepoint_range,
            'yearly_seasonality': yearly_seasonality,
            'weekly_seasonality': weekly_seasonality,
            'daily_seasonality': daily_seasonality,
            'seasonality_mode': seasonality_mode,
            'seasonality_prior_scale': seasonality_prior_scale,
            'changepoint_prior_scale': changepoint_prior_scale,
            'interval_width': interval_width,
            'uncertainty_samples': uncertainty_samples
        }
        
        model = train_prophet_model(params, train_data_global)
        
        # Prédictions sur l'ensemble de validation
        future = model.make_future_dataframe(periods=len(val_data_global), freq='M')
        forecast = model.predict(future)
        
        # Calcul des métriques
        y_pred = forecast.tail(len(val_data_global))['yhat'].values
        y_true = val_data_global['y'].values
        
        rmse = np.sqrt(mean_squared_error(y_true, y_pred))
        mae = mean_absolute_error(y_true, y_pred)
        
        # Score combiné (70% RMSE, 30% MAE)
        score = 0.7 * rmse + 0.3 * mae
        
        # Si le score est inf ou trop grand, retourner une grande valeur finie
        if np.isinf(score) or score > 1e10:
            return 1e10
        return score
    
    except Exception as e:
        print(f"Erreur lors de l'évaluation: {str(e)}")
        return 1e10  # Retourner une grande valeur finie au lieu de inf

def optimize_parameters(country_category_data):
    # Préparation des données pour Prophet
    prophet_data = country_category_data[['Month', 'Qty']].rename(
        columns={'Month': 'ds', 'Qty': 'y'}
    )
    
    # Division train/validation (80/20)
    train_size = int(len(prophet_data) * 0.8)
    global train_data_global
    global val_data_global
    train_data_global = prophet_data[:train_size].copy()  # Utilisation de .copy() pour éviter les fuites de mémoire
    val_data_global = prophet_data[train_size:].copy()
    
    # Initialisation du tuner avec moins d'itérations
    conf_dict = dict()
    conf_dict['initial_random'] = 5  # Réduit le nombre d'évaluations initiales
    conf_dict['num_iteration'] = 10  # Réduit le nombre total d'itérations
    
    tuner = Tuner(
        param_dict=param_space,
        objective=objective_function,
        conf_dict=conf_dict
    )
    
    # Optimisation
    results = tuner.minimize()
    
    # Nettoyage explicite de la mémoire
    del train_data_global
    del val_data_global
    
    return results['best_params'], results['best_objective']

# Optimisation pour chaque combinaison pays/catégorie
optimization_results = {}

for (country, category, companyname), group in aggregated_data.groupby(['Country', 'Category', 'Society']):
    print(f"\nOptimisation pour {category} en {country} pour le client {companyname}")
    
    if len(group) < 2:
        print(f"Pas assez de données pour {category} en {country} pour le client {companyname}, ignoré.")
        continue
        
    best_params, best_score = optimize_parameters(group)
    
    optimization_results[(country, category, companyname)] = {
        'best_params': best_params,
        'best_score': best_score
    }
    
    print(f"Meilleur score: {best_score}")
    print("Meilleurs paramètres:")
    for param, value in best_params.items():
        print(f"{param}: {value}")

# Sauvegarde des résultats
import json

# Conversion des résultats en format JSON-compatible
json_results = {}
for (country, category, companyname), result in optimization_results.items():
    key = f"{country}_{category}_{companyname}"
    json_results[key] = {
        'best_params': {k: str(v) for k, v in result['best_params'].items()},
        'best_score': float(result['best_score'])
    }

# Sauvegarde des résultats
with open('prophet_optimization_results_with_category_and_customer.json', 'w') as f:
    json.dump(json_results, f, indent=4)

print("Résultats d'optimisation sauvegardés dans 'prophet_optimization_results_with_category_and_customer.json'")
