import boto3
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns


class EDA:
    def __init__(self, df: pd.DataFrame):
        """
        EDA class constructor
        :param df: pandas DataFrame
        """
        self.df = df

    # --------- Basic info ----------
    def basic_info(self):
        print(self.df.info())
        print(self.df.describe())

    def check_missing(self):
        print("Missing values per column:")
        print(self.df.isna().sum())

    def check_duplicates(self):
        print("Number of duplicate rows:", self.df.duplicated().sum())

    def shape(self):
        print("DataFrame shape:", self.df.shape)

    def dtypes(self):
        print("Data types of columns:")
        print(self.df.dtypes)

    # --------- Visualizations ----------
    def plot_price_distribution(self):
        plt.figure(figsize=(8, 5))
        sns.histplot(self.df["Price"], bins=30)
        plt.title("Price Distribution")
        plt.show()

    def scatter_price_room(self):
        sns.scatterplot(data=self.df, x="Price", y="Room")
        plt.show()

    def scatter_price_area(self):
        sns.scatterplot(data=self.df, x="Price", y="Area")
        plt.show()

    def pairplot(self):
        sns.pairplot(self.df)
        plt.show()

    def barplot_area_price(self, top_n=10):
        plt.figure(figsize=(12, 6))
        ax = sns.barplot(data=self.df[:top_n], x="Area", y="Price", estimator=np.median)
        ax.set_xlabel("Area", fontsize=15)
        ax.set_ylabel("Price", fontsize=15)
        ax.set_title("Bivariate analysis of Price and Area", fontsize=20)
        plt.show()

    def boxplot_price(self):
        sns.boxplot(x=self.df["Price"])
        plt.show()

    # --------- Pivot Tables ----------
    def pivot_price_room(self):
        return pd.pivot_table(self.df, values="Price", index="Room", aggfunc=np.mean)

    def pivot_price_area(self):
        return pd.pivot_table(self.df, values="Price", index="Area", aggfunc=np.mean)

    # --------- Top prices ----------
    def top_prices(self, top_n=5):
        return self.df.sort_values("Price", ascending=False).head(top_n)

    # --------- S3 File Operations ----------
    @staticmethod
    def download_from_s3(bucket_name, s3_file_key, local_file_path, region_name="us-east-1"):
        s3 = boto3.client("s3", region_name=region_name)
        try:
            s3.download_file(bucket_name, s3_file_key, local_file_path)
            print(
                f"✅ File downloaded successfully from s3://{bucket_name}/{s3_file_key} to {local_file_path}"
            )
        except Exception as e:
            print("❌ Error downloading file:", e)

    @staticmethod
    def upload_to_s3(local_file_path, bucket_name, s3_file_key):
        s3 = boto3.client("s3")
        try:
            s3.upload_file(local_file_path, bucket_name, s3_file_key)
            print(f"File uploaded successfully to s3://{bucket_name}/{s3_file_key}")
        except Exception as e:
            print("Error uploading file:", e)
