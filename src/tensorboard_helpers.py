import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

def create_barplots(epoch: int, semicom_val_data: pd.DataFrame, mse: list, rmse: list, mae: list) -> tuple:
    """
    Creates barplots for the error measures

    Parameters
    ----------
    epoch : int
        Current epoch
    semicom_val_data : pd.DataFrame
        Dataframe with the validation data
    mse : list
        List with the mean squared error values
    rmse : list
        List with the root mean squared error values
    mae : list
        List with the mean absolute error values

    Returns
    -------
    tuple
        Tuple with the barplots for the error measures
    """

    fig1 = plt.figure(figsize=(20,10))
    plt.bar(np.arange(len(mse)), mse)
    plt.xlabel('PPM parameter')
    plt.ylabel('MSE')
    plt.grid(visible=True, which='major', axis='both', )
    plt.title('Mean squared error (MSE), Epoch {}'.format(epoch + 1))
    plt.xticks(np.arange(len(mse)),semicom_val_data.label_meanings, rotation=90, fontsize=8)
    plt.tight_layout()

    fig2 = plt.figure(figsize=(20,10))
    plt.bar(np.arange(len(rmse)), rmse)
    plt.xlabel('PPM parameter')
    plt.ylabel('RMSE')
    plt.grid(visible=True, which='major', axis='both', )
    plt.title('Root mean squared error (RMSE), Epoch {}'.format(epoch + 1))
    plt.xticks(np.arange(len(rmse)),semicom_val_data.label_meanings, rotation=90, fontsize=8)
    plt.tight_layout()

    fig3 = plt.figure(figsize=(20,10))
    plt.bar(np.arange(len(mae)), mae)
    plt.xlabel('PPM parameter')
    plt.ylabel('MAE')
    plt.grid(visible=True, which='major', axis='both', )
    plt.title('Mean absolute error (MAE), Epoch {}'.format(epoch + 1))
    plt.xticks(np.arange(len(mae)),semicom_val_data.label_meanings, rotation=90, fontsize=8)
    plt.tight_layout()

    return fig1, fig2, fig3