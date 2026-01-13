import numpy as np
import pandas as pd
from sklearn.metrics.pairwise import cosine_similarity
from scipy.sparse import csr_matrix, lil_matrix
from pyspark.sql import SparkSession
from pyspark import SparkConf
from pyspark.sql.functions import col
from pyspark.sql import functions as F
from tqdm import tqdm
from dotenv import load_dotenv
import os 
from src.logger_config import setup_logger

# Configuration du logger pour le main
logger = setup_logger(__name__)

load_dotenv()

class CosineRecommender:
    def __init__(self, similarity_threshold=0.8, chunk_size=1000):
        logger.info(f"Initializing CosineRecommender with threshold={similarity_threshold}, chunk_size={chunk_size}")
        self.similarity_threshold = similarity_threshold
        self.chunk_size = chunk_size
        
        # Dictionnaire qui contiendra { vertical: { "user_product_matrix": ..., 
        #                                          "similarity_matrix": ..., 
        #                                          "user_mapping": ..., 
        #                                          "product_mapping": ... } }
        self.models_per_vertical = {}
        
        # Dictionnaire pour connaître le vertical de chaque user
        self.user_vertical_map = {}

    def _create_spark_session(self):
        logger.info("Creating Spark session...")
        conf = SparkConf().setAppName('CosineProductRecommendation') \
            .setMaster('local[*]') \
            .set('spark.logConf', 'true') \
            .set("spark.driver.memory", "8g") \
            .set("spark.executor.memory", "8g") \
            .set('spark.ui.enabled', 'false') \
            .set('spark.driver.extraClassPath', 'jars/mssql-jdbc-7.2.2.jre8.jar')
        
        spark = SparkSession.builder.config(conf=conf).getOrCreate()
        logger.info("Spark session created successfully")
        return spark
    
    def _load_data(self):
        logger.info("Starting data loading process...")
        spark = self._create_spark_session()
        
        try:
            logger.info("Executing SQL query to fetch data...")
            server = os.getenv("server")
            database = os.getenv("database")
            username = os.getenv("username")
            password = os.getenv("password")
            
            # Création de l'URL JDBC
            jdbc_url = f"jdbc:sqlserver://{server}:{1433};database={database}"
            
            # Requête SQL
            sql_data = """
                SELECT
                    t2.OrderId,
                    t1.UserId,
                    t2.ProductId,
                    t4.Name AS ProductName,
                    COALESCE(CAST(t5a.Id AS NVARCHAR(MAX)), CAST(t5b.Id AS NVARCHAR(MAX))) AS CompanyId,
                    LOWER(COALESCE(CAST(t5a.Name AS NVARCHAR(MAX)), CAST(t5b.Name AS NVARCHAR(MAX)))) AS CompanyName,
                    SUM(t2.Quantity) AS Qty,
                    SUM(t2.Total) AS Amount
                FROM
                    ods_pep.dbo.Orders t1
                JOIN ods_pep.dbo.OrderLine t2 
                    ON t1.Id = t2.OrderId
                LEFT JOIN ods_pep.dbo.Product t4 
                    ON t4.Id = t2.ProductId
                LEFT JOIN ods_pep.dbo.Users t3 
                    ON t3.Id = t1.UserId
                LEFT JOIN ods_pep.dbo.Company t5a 
                    ON t5a.Id = t3.CompanyId
                LEFT JOIN ods_pep.dbo.UserErrors ue 
                    ON ue.Id = t1.UserId
                LEFT JOIN ods_pep.dbo.Company t5b 
                    ON t5b.Id = ue.CompanyId
                WHERE
                    t2.Status IN ('DIS', 'IP')
                    AND t1.Status IN ('DIS', 'IP')
                    AND t1.TestMode = 0
                GROUP BY
                    t2.OrderId,
                    t1.UserId,
                    t2.ProductId,
                    t4.Name,
                    t5a.Name,
                    t5b.Name,
                    t5a.Id,
                    t5b.Id
            """
            
            # Chargement des données
            df = spark.read.format("jdbc") \
                .option("url", jdbc_url) \
                .option("query", sql_data) \
                .option("user", username) \
                .option("password", password) \
                .option("driver", "com.microsoft.sqlserver.jdbc.SQLServerDriver") \
                .load()
            
            pandas_df = df.toPandas()
            logger.info(f"Data loaded successfully. Shape: {pandas_df.shape}")
            logger.debug(f"Columns in dataset: {pandas_df.columns.tolist()}")
            return pandas_df
            
        except Exception as e:
            logger.error(f"Error loading data: {str(e)}")
            raise

    def _build_item_similarity(self, df_subset):
        """
        Construit la matrice user-product et la matrice de similarité items 
        pour un dataframe correspondant à un vertical spécifique.
        Retourne un dictionnaire contenant la matrice, la similarité, et les mappings.
        """
        # On identifie chaque user et chaque produit au sein du vertical
        rows = df_subset['UserId'].astype('category').cat.codes
        cols = df_subset['ProductId'].astype('category').cat.codes
        data = df_subset['Qty'].astype(np.float32)
        
        # Création des mappings user -> index et product -> index
        user_mapping = dict(enumerate(df_subset['UserId'].astype('category').cat.categories))
        product_mapping = dict(enumerate(df_subset['ProductId'].astype('category').cat.categories))
        
        user_product_matrix = csr_matrix(
            (data, (rows, cols)),
            shape=(len(user_mapping), len(product_mapping))
        )
        
        logger.info(f"Building item similarity for vertical subset: {df_subset['Vertical'].iloc[0]}")
        logger.info(f"Shape of user-product matrix: {user_product_matrix.shape}")
        
        n_products = user_product_matrix.shape[1]
        similarity_matrix = lil_matrix((n_products, n_products), dtype=np.float32)
        
        # Calcul par chunks pour éviter les problèmes de mémoire
        total_chunks = (n_products + self.chunk_size - 1) // self.chunk_size
        
        with tqdm(total=total_chunks, desc=f"Similarities (vertical={df_subset['Vertical'].iloc[0]})") as pbar:
            for i in range(0, n_products, self.chunk_size):
                end = min(i + self.chunk_size, n_products)
                chunk = user_product_matrix.T[i:end]
                
                chunk_similarities = cosine_similarity(
                    chunk, user_product_matrix.T, dense_output=False
                )
                # Appliquer le seuil de similarité
                chunk_similarities.data[chunk_similarities.data < self.similarity_threshold] = 0
                chunk_similarities.eliminate_zeros()
                similarity_matrix[i:end] = chunk_similarities
                pbar.update(1)
        
        similarity_matrix = similarity_matrix.tocsr()
        
        return {
            "user_product_matrix": user_product_matrix,
            "similarity_matrix": similarity_matrix,
            "user_mapping": user_mapping,
            "product_mapping": product_mapping
        }
    
    def fit(self):
        logger.info("Starting model fitting process...")
        try:
            # Chargement des données brutes
            self.df = self._load_data()
            
            # Chargement du fichier vertical
            df_vertical = pd.read_excel("/srv/BI/TM/00_AI/04-Sales_Predictions/models/recommendation_netflix_algo/Vertical_files.xlsx")
            
            # Merge pour récupérer la colonne 'Vertical' (ou autre nom similaire)
            self.df = pd.merge(self.df, df_vertical, on="CompanyName", how='inner')
            logger.info(f"Data shape after merging with vertical file: {self.df.shape}")
            
            # Construire un mapping User -> Vertical
            # (en supposant qu'un UserId n'appartient qu'à un seul vertical)
            user_vertical_df = self.df[['UserId', 'Vertical']].drop_duplicates()
            self.user_vertical_map = dict(zip(user_vertical_df['UserId'], user_vertical_df['Vertical']))
            
            # Séparer les données par vertical et construire un modèle par vertical
            for vert, group_df in self.df.groupby('Vertical'):
                if group_df.empty:
                    continue
                model_data = self._build_item_similarity(group_df)
                self.models_per_vertical[vert] = model_data
            
            logger.info("Model fitting completed successfully for all verticals.")
            return self
            
        except Exception as e:
            logger.error(f"Error during model fitting: {str(e)}")
            raise
    
    def recommend(self, user_id, n_recommendations=5):
        logger.debug(f"Generating recommendations for user_id={user_id}")
        try:
            # Identifier le vertical de l'utilisateur
            if user_id not in self.user_vertical_map:
                logger.warning(f"User {user_id} not found or no vertical associated.")
                return pd.DataFrame()
            
            vert = self.user_vertical_map[user_id]
            if vert not in self.models_per_vertical:
                logger.warning(f"No model found for vertical {vert}.")
                return pd.DataFrame()
            
            model_data = self.models_per_vertical[vert]
            user_product_matrix = model_data["user_product_matrix"]
            similarity_matrix = model_data["similarity_matrix"]
            user_mapping = model_data["user_mapping"]
            product_mapping = model_data["product_mapping"]
            
            # Convertir user_id en index interne
            user_idx = None
            for idx, uid in user_mapping.items():
                if uid == user_id:
                    user_idx = idx
                    break
            
            if user_idx is None:
                logger.warning(f"User {user_id} not found in mapping for vertical {vert}.")
                return pd.DataFrame()
            
            # Obtenir les produits déjà achetés par l'utilisateur
            user_products = user_product_matrix[user_idx].toarray().flatten()
            purchased_products = np.where(user_products > 0)[0]
            
            if len(purchased_products) == 0:
                logger.warning(f"No purchase history found for user {user_id} in vertical {vert}.")
                return pd.DataFrame()
            
            # Calculer les scores de recommandation
            recommendation_scores = np.zeros(similarity_matrix.shape[1], dtype=np.float32)
            
            for prod_idx in purchased_products:
                similar_products = similarity_matrix[prod_idx]
                if hasattr(similar_products, 'toarray'):
                    # CSR matrix
                    recommendation_scores += similar_products.toarray().flatten() * user_products[prod_idx]
                else:
                    # Numpy array (rarement le cas ici)
                    recommendation_scores += similar_products * user_products[prod_idx]
            
            # Mettre à zéro les scores des produits déjà achetés
            recommendation_scores[purchased_products] = 0
            
            # Obtenir les top N recommandations
            top_indices = np.argsort(recommendation_scores)[::-1][:n_recommendations]
            top_scores = recommendation_scores[top_indices]
            
            # Filtrer les scores nuls
            valid_mask = top_scores > 0
            top_indices = top_indices[valid_mask]
            top_scores = top_scores[valid_mask]
            
            if len(top_indices) == 0:
                logger.warning(f"No valid recommendations found for user {user_id} in vertical {vert}.")
                return pd.DataFrame()
            
            # Convertir les indices en ProductId
            recommendations_df = pd.DataFrame({
                'UserId': [user_id] * len(top_indices),
                'ProductId': [product_mapping[idx] for idx in top_indices],
                'Score': top_scores
            })
            
            logger.debug(f"Generated {len(recommendations_df)} recommendations for user {user_id}")
            return recommendations_df
            
        except Exception as e:
            logger.error(f"Error generating recommendations for user {user_id}: {str(e)}")
            raise
    
    def batch_recommend(self, output_path, n_recommendations=5, batch_size=100):
        """
        Générer des recommandations pour tous les utilisateurs par lots.
        On utilise self.user_vertical_map pour itérer sur tous les utilisateurs connus.
        """
        logger.info(f"Starting batch recommendations for all users (batch_size={batch_size})")
        try:
            all_recommendations = []
            user_ids = list(self.user_vertical_map.keys())
            total_users = len(user_ids)
            
            logger.info(f"Processing recommendations for {total_users} users")
            with tqdm(total=total_users, desc="Processing users") as pbar:
                for i in range(0, total_users, batch_size):
                    batch_users = user_ids[i:i + batch_size]
                    logger.info(f"Processing batch {i//batch_size + 1}, users {i} to {min(i + batch_size, total_users)}")
                    
                    for user_id in batch_users:
                        user_recommendations = self.recommend(user_id, n_recommendations)
                        if not user_recommendations.empty:
                            all_recommendations.append(user_recommendations)
                        pbar.update(1)
            
            if all_recommendations:
                final_recommendations = pd.concat(all_recommendations, ignore_index=True)
                # Load data for getting back some information 
                df_for_merge = (
                    self.df[['UserId', 'CompanyName', 'Vertical']]
                    .drop_duplicates()
                )

                # Merge final pour enrichir 'final_recommendations'
                # On suppose que 'final_recommendations' contient déjà les colonnes 'UserId' et 'ProductId'
                final_recommendations = final_recommendations.merge(
                    df_for_merge, 
                    on=['UserId'], 
                    how='left'
                )
                final_recommendations.to_csv(output_path, index=False)
                
                
                
                logger.info(f"Successfully saved {len(final_recommendations)} recommendations to {output_path}")
            else:
                logger.warning("No recommendations were generated for any user")
                
        except Exception as e:
            logger.error(f"Error during batch recommendations: {str(e)}")
            raise

if __name__ == "__main__":
    try:
        logger.info("Starting recommendation system")
        with tqdm(total=3, desc="Machine Learning Pipeline") as pbar:
            logger.info("Initializing recommender system")
            recommender = CosineRecommender(similarity_threshold=0.5, chunk_size=1000)
            pbar.update(1)

            logger.info("Fitting the model")
            recommender.fit()
            pbar.update(1)
            
            logger.info("Generating recommendations")
            recommender.batch_recommend("cosine_recommendations.csv")
            
           
           
            pbar.update(1)
            
        logger.info("Recommendation process completed successfully")
        
    except Exception as e:
        logger.error(f"Fatal error in main execution: {str(e)}")
        raise
