import torch
import torch.nn as nn
import pickle
import numpy as np
import pandas as pd
from sklearn.preprocessing import LabelBinarizer
from sklearn.preprocessing import StandardScaler 
from sklearn.metrics import mean_squared_error
from sklearn.model_selection import train_test_split
from itertools import product
# TODO: CHECK THAT WE CAN USE STANDARDSCALER FROM SCIKITLEARN
import matplotlib.pyplot as plt
import argparse

class Regressor(nn.Module):

    def __init__(self, x, nb_epoch = 1000, learning_rate=0.1, 
        hidden_layers=[10, 10, 10, 10], dropout=0.0):
        # You can add any input parameters you need
        # Remember to set them with a default value for LabTS tests
        """ 
        Initialise the model.
          
        Arguments:
            - x {pd.DataFrame} -- Raw input data of shape 
                (batch_size, input_size), used to compute the size 
                of the network.
            - nb_epoch {int} -- number of epochs to train the network.
            - learning_rate {float} -- Learning rate for the optimizer.
            - hidden_layers {list} -- List defining the size of each hidden layer.

        """

        #######################################################################
        #                       ** START OF YOUR CODE **
        #######################################################################
        super(Regressor, self).__init__()
        X, _ = self._preprocessor(x, training = True)
        self.input_size = X.shape[1]
        self.output_size = 1
        self.nb_epoch = nb_epoch 
        self.learning_rate = learning_rate
        self.dropout = dropout

        layers = []
        input_dim = self.input_size
        max_neurons = max(hidden_layers)
        added_dropout = False

        for hidden_dim in hidden_layers:
            layers.append(nn.Linear(input_dim, hidden_dim))
            layers.append(nn.ReLU())
            if dropout > 0.0 and (not added_dropout) and hidden_dim == max_neurons:
                layers.append(nn.Dropout(dropout))
            input_dim = hidden_dim

        layers.append(nn.Linear(input_dim, self.output_size))

        self.layers = nn.Sequential(*layers)

        #######################################################################
        #                       ** END OF YOUR CODE **
        #######################################################################

    def _preprocessor(self, x, y=None, training=False):
        """ 
        Preprocess input of the network.
        Arguments:
            - x {pd.DataFrame} -- Raw input array of shape 
                (batch_size, input_size).
            - y {pd.DataFrame} -- Raw target array of shape (batch_size, 1).
            - training {boolean} -- Boolean indicating if we are training or 
                testing the model.
        Returns:
            - {torch.tensor} or {numpy.ndarray} -- Preprocessed input array.
            - {torch.tensor} or {numpy.ndarray} -- Preprocessed target array.
        """
        #x = x.fillna(x.mean())  # Fill missing values

        # Handle categorical data in 'ocean_proximity'
        
        if 'ocean_proximity' in x.columns:
            if training:
                self.lb = LabelBinarizer()
                ocean_proximity_encoded = self.lb.fit_transform(x['ocean_proximity'])
            else:
                ocean_proximity_encoded = self.lb.transform(x['ocean_proximity'])
            
            ocean_proximity_df = pd.DataFrame(
                ocean_proximity_encoded, 
                columns=self.lb.classes_ 
            ).reset_index(drop=True)

            x = x.drop('ocean_proximity', axis=1).reset_index(drop=True)
            x = pd.concat([x, ocean_proximity_df], axis=1)
        

        numeric_columns = x.select_dtypes(include=[np.number]).columns
        if training:
            self.scaler = StandardScaler()
            x[numeric_columns] = self.scaler.fit_transform(x[numeric_columns])
        else:
            x[numeric_columns] = self.scaler.transform(x[numeric_columns])

        if y is not None:
            y = y.values

        x = x.fillna(x.mean())

        return x.values, y

        #######################################################################
        #                       ** END OF YOUR CODE **
        #######################################################################
    
    
    def forward(self, input):
        return self.layers(input)
        
    def fit(self, x, y, checkpoints = [250,500,750,1000]):
        """
        Regressor training function

        Arguments:
            - x {pd.DataFrame} -- Raw input array of shape 
                (batch_size, input_size).
            - y {pd.DataFrame} -- Raw output array of shape (batch_size, 1).

        Returns:
            self {Regressor} -- Trained model.

        """

        #######################################################################
        #                       ** START OF YOUR CODE **
        #######################################################################

        X, Y = self._preprocessor(x, y = y, training = True) # Do not forget
        X = torch.tensor(X, dtype=torch.float32)
        Y = torch.tensor(Y, dtype=torch.float32).view(-1, 1)

        self.optimiser = torch.optim.Adam(self.parameters(), lr=self.learning_rate)
        self.loss_function = nn.MSELoss()

        self.train()
        loss_checkpoints = {}
        for ep in range(self.nb_epoch):
            preds = self(X)
            loss = self.loss_function(preds, Y)
            self.optimiser.zero_grad()
            loss.backward()
            self.optimiser.step()
            if ep in checkpoints:
                loss_checkpoints[ep] = loss.item()
        return loss_checkpoints

        #######################################################################
        #                       ** END OF YOUR CODE **
        #######################################################################

            
    def predict(self, x):
        """
        Output the value corresponding to an input x.

        Arguments:
            x {pd.DataFrame} -- Raw input array of shape 
                (batch_size, input_size).

        Returns:
            {np.ndarray} -- Predicted value for the given input (batch_size, 1).

        """

        X, _ = self._preprocessor(x, training = False) # Do not forget
        X = torch.tensor(X, dtype=torch.float32)
        self.eval()
        with torch.no_grad():
            preds = self(X).numpy()
        return preds

    def score(self, x, y):
        """
        Function to evaluate the model accuracy on a validation dataset.

        Arguments:
            - x {pd.DataFrame} -- Raw input array of shape 
                (batch_size, input_size).
            - y {pd.DataFrame} -- Raw output array of shape (batch_size, 1).

        Returns:
            {float} -- Quantification of the efficiency of the model.

        """

        #######################################################################
        #                       ** START OF YOUR CODE **
        #######################################################################

        X, Y = self._preprocessor(x, y = y, training = False) # Do not forget
        X = torch.tensor(X, dtype=torch.float32)
        Y = torch.tensor(Y, dtype=torch.float32).view(-1, 1)
        self.eval()
        with torch.no_grad():
            preds = self(X).numpy()
            true_vals = Y.numpy()
        mse = mean_squared_error(Y.numpy(), preds)
        mape = np.mean(np.abs((true_vals - preds) / true_vals)) * 100
        return mse, mape

        #######################################################################
        #                       ** END OF YOUR CODE **
        #######################################################################


def save_regressor(trained_model): 
    """ 
    Utility function to save the trained regressor model in part2_model.pickle.
    """
    # If you alter this, make sure it works in tandem with load_regressor
    with open('part2_model.pickle', 'wb') as target:
        pickle.dump(trained_model, target)
    print("\nSaved model in part2_model.pickle\n")


def load_regressor(): 
    """ 
    Utility function to load the trained regressor model in part2_model.pickle.
    """
    # If you alter this, make sure it works in tandem with save_regressor
    with open('part2_model.pickle', 'rb') as target:
        trained_model = pickle.load(target)
    print("\nLoaded model in part2_model.pickle\n")
    return trained_model

def split_data(x,y, test_size=0.2, validation_size=0.2):
    x_train_validate, x_test, y_train_validate, y_test = train_test_split(
        x, y, test_size=test_size, random_state=42
    )

    relative_validation_size = validation_size / (1 - test_size)

    x_train, x_validate, y_train, y_validate = train_test_split(
        x_train_validate, y_train_validate, test_size=relative_validation_size, random_state=42
    )
    return x_train, x_validate, x_test, y_train, y_validate, y_test

def perform_hyperparameter_search(x_train, y_train, x_validate, y_validate): 
    # Ensure to add whatever inputs you deem necessary to this function
    """
    Performs a hyper-parameter for fine-tuning the regressor implemented 
    in the Regressor class.

    Arguments:
        data: panda dataframe containing features x and target column y
        output_label: string containing the name of the target column
        
    Returns:
        best hyper parameter dictionary

    """

    #######################################################################
    #                       ** START OF YOUR CODE **
    #######################################################################

    # This problem is not particularly complex so reasonable limitations
    # were chosen on the grid search for this mode.
    # It is possible to mix neurons per layer like [64,32]
    # but too computational intense to compute all those cases.
    neuron_numbers_per_layer = [16,32,64]
    max_layers = 3
    epochs = [250, 500, 750, 1000] 
    max_epochs = 1000
    dropouts = [0.0, 0.1, 0.2, 0.3]
    learning_rates = [0.01, 0.1]

    best_params = None
    best_loss_error = float('inf')

    for layers in range(1, max_layers + 1):
        combos_grid_search = product(neuron_numbers_per_layer, dropouts, learning_rates)
        for neurons, dropout, learning_rate in combos_grid_search:
            hidden_layers = [neurons] * layers
            
            regressor = Regressor(x_train, max_epochs, learning_rate, hidden_layers, dropout)
            loss_checkpoints = regressor.fit(x_train, y_train, epochs)

            for ep, loss_error_mse in loss_checkpoints.items():
                print(f"Testing config: Layers={layers}, Neurons={neurons}, Epoch={ep}, "
                      f"Dropout={dropout}, Learning Rate={learning_rate}, Validation Error={loss_error_mse}")

                if loss_error_mse < best_loss_error:
                    best_loss_error = loss_error_mse
                    best_params = {
                        "layers": layers,
                        "neurons_per_layer": neurons,
                        "epochs": ep,  # Best epoch from the checkpoints
                        "dropout": dropout,
                        "learning_rate": learning_rate,
                        "loss_error": best_loss_error,
                    }
    
    return best_params


    #######################################################################
    #                       ** END OF YOUR CODE **
    #######################################################################

#
def experiment_layers_zoomed(x_train, y_train, x_validate, y_validate, filename="layers_zoomed.png"):
    results = {}
    for layers in range(1, 6):
        hidden_layers = [64] * layers
        regressor = Regressor(x_train, nb_epoch=750, learning_rate=0.01, hidden_layers=hidden_layers, dropout=0.0)
        loss_checkpoints = regressor.fit(x_train, y_train, checkpoints=list(range(1, 1001)))
        results[layers] = loss_checkpoints


    plt.figure(figsize=(10, 6))
    for layers, losses in results.items():
        # Get only the available epochs >= 700
        epochs_zoomed = [ep for ep in losses.keys() if ep >= 700]
        losses_zoomed = [losses[ep] for ep in epochs_zoomed]

        plt.plot(epochs_zoomed, losses_zoomed, label=f"{layers} Layers")

    plt.xlabel('Epochs (700 to 1000)')
    plt.ylabel('Validation Loss (MSE)')
    plt.title('Zoomed Validation Loss Over Epochs for Different Number of Layers')
    plt.legend(title="Number of Layers")
    plt.grid()
    
    # Save the plot instead of showing it
    plt.savefig(filename)
    plt.close()

def experiment_learning_rate_zoomed(x_train, y_train, x_validate, y_validate, filename="learning_rate_zoomed.png"):
    results = {}
    for lr in np.arange(0.01, 0.11, 0.01):
        regressor = Regressor(x_train, nb_epoch=750, learning_rate=lr, hidden_layers=[64, 64, 64], dropout=0.0)
        loss_checkpoints = regressor.fit(x_train, y_train, checkpoints=list(range(1, 1001)))
        results[lr] = loss_checkpoints

    plt.figure(figsize=(10, 6))
    for lr, losses in results.items():
        # Get only the available epochs >= 700
        epochs_zoomed = [ep for ep in losses.keys() if ep >= 700]
        losses_zoomed = [losses[ep] for ep in epochs_zoomed]

        plt.plot(epochs_zoomed, losses_zoomed, label=f"Learning Rate = {lr}")

    plt.xlabel('Epochs (700 to 1000)')
    plt.ylabel('Validation Loss (MSE)')
    plt.title('Zoomed Validation Loss Over Epochs for Different Learning Rates')
    plt.legend(title="Learning Rate")
    plt.grid()
    
    # Save the plot instead of showing it
    plt.savefig(filename)
    plt.close()

def experiment_dropout_zoomed(x_train, y_train, x_validate, y_validate, filename="dropout_zoomed.png"):
    results = {}
    for dropout_rate in [0.0, 0.1, 0.2, 0.3]:
        regressor = Regressor(x_train, nb_epoch=750, learning_rate=0.01, hidden_layers=[64, 64, 64], dropout=dropout_rate)
        loss_checkpoints = regressor.fit(x_train, y_train, checkpoints=list(range(1, 1001)))
        results[dropout_rate] = loss_checkpoints

    plt.figure(figsize=(10, 6))
    for dropout, losses in results.items():
        # Get only the available epochs >= 700
        epochs_zoomed = [ep for ep in losses.keys() if ep >= 700]
        losses_zoomed = [losses[ep] for ep in epochs_zoomed]

        plt.plot(epochs_zoomed, losses_zoomed, label=f"Dropout = {dropout}")

    plt.xlabel('Epochs (700 to 1000)')
    plt.ylabel('Validation Loss (MSE)')
    plt.title('Zoomed Validation Loss Over Epochs for Different Dropout Rates')
    plt.legend(title="Dropout Rate")
    plt.grid()
    
    # Save the plot instead of showing it
    plt.savefig(filename)
    plt.close()

def example_main(hyper_param_search, plot_graph):

    output_label = "median_house_value"

    # Use pandas to read CSV data as it contains various object types
    # Feel free to use another CSV reader tool
    # But remember that LabTS tests take Pandas DataFrame as inputs
    
    # Uses 60/20/20 split for train/validate/test
    # Once best hyper parameter are chosen, best model is retrained on
    # train + validation, and then tested on the withheld overall test set
    data = pd.read_csv("housing.csv") 
    x = data.loc[:, data.columns != output_label]
    y = data.loc[:, [output_label]]
    x_train, x_validate, x_test, y_train, y_validate, y_test = split_data(
                                                                    x, y, 0.2, 0.2)
    if plot_graph:
        experiment_layers_zoomed(x_train, y_train, x_validate, y_validate, filename="layers_zoomed.png")
        experiment_learning_rate_zoomed(x_train, y_train, x_validate, y_validate, filename="learning_rate_zoomed.png")
        experiment_dropout_zoomed(x_train, y_train, x_validate, y_validate, filename="dropout_zoomed.png")
    
    
    if hyper_param_search:
        best_params = perform_hyperparameter_search(
            x_train, y_train, x_validate, y_validate)
        print(f"Optimal Hyperparameters: {best_params}")
    else:
        # Some defaults
        best_params = {
            "layers": 2,
            "neurons_per_layer": 64,
            "epochs": 1000,
            "dropout": 0.2,
            "learning_rate": 0.001,
        }

    # Splitting input and output
    x_train_combined = pd.concat([x_train, x_validate])
    y_train_combined = pd.concat([y_train, y_validate])

    regressor = Regressor(
        x_train_combined,
        nb_epoch=best_params["epochs"],
        learning_rate=best_params["learning_rate"],
        hidden_layers=[best_params["neurons_per_layer"]] * best_params["layers"],
        dropout=best_params["dropout"],
    )

    regressor.fit(x_train_combined, y_train_combined)
    save_regressor(regressor)

    test_error_mse, test_error_mape = regressor.score(x_test, y_test)
    print(f"\nTest Error (MSE): {test_error_mse}\n")
    print(f"\nTest Error (MAPE): {test_error_mape}\n")

if __name__ == "__main__":
     # Default values
    plot_graph = False
    hyperparameter_search = False

    parser = argparse.ArgumentParser()
    parser.add_argument('--hps', action='store_true', help='Perform hyperparameter search if this flag is set.')
    parser.add_argument('--plot', action='store_true', help='Plot graphs for hyperparameter tuning.')
    args = parser.parse_args()
    if args.plot:
        print("Plotting graphs for hyperparameter tuning")
        plot_graph = True

    if args.hps:
        print("Performing hyperparameter search")
        hyperparameter_search = True
    
    
    example_main(hyperparameter_search, plot_graph)

