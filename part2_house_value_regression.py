import torch
import torch.nn as nn
import pickle
import numpy as np
import pandas as pd
from sklearn.preprocessing import LabelBinarizer
from sklearn.preprocessing import StandardScaler 
from sklearn.metrics import mean_squared_error
# TODO: CHECK THAT WE CAN USE STANDARDSCALER FROM SCIKITLEARN

class Regressor(nn.Module):

    def __init__(self, x, nb_epoch = 1000, learning_rate=0.1, hidden_layers=[10, 10, 10, 10]):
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

        layers = []
        input_dim = self.input_size

        for hidden_dim in hidden_layers:
            layers.append(nn.Linear(input_dim, hidden_dim))
            layers.append(nn.ReLU())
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
        
    def fit(self, x, y):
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
        for ep in range(self.nb_epoch):
            preds = self(X)
            loss = self.loss_function(preds, Y)
            self.optimiser.zero_grad()
            loss.backward()
            self.optimiser.step()
            if ep % 10 == 0:
                print(f"Epoch {ep}, Loss: {loss.item()}")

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
        # mse = mean_squared_error(Y.numpy(), preds)
        mape = np.mean(np.abs((true_vals - preds) / true_vals)) * 100
        return mape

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



def perform_hyperparameter_search(): 
    # Ensure to add whatever inputs you deem necessary to this function
    """
    Performs a hyper-parameter for fine-tuning the regressor implemented 
    in the Regressor class.

    Arguments:
        Add whatever inputs you need.
        
    Returns:
        The function should return your optimised hyper-parameters. 

    """

    #######################################################################
    #                       ** START OF YOUR CODE **
    #######################################################################

    return  # Return the chosen hyper parameters

    #######################################################################
    #                       ** END OF YOUR CODE **
    #######################################################################



def example_main():

    output_label = "median_house_value"

    # Use pandas to read CSV data as it contains various object types
    # Feel free to use another CSV reader tool
    # But remember that LabTS tests take Pandas DataFrame as inputs
    data = pd.read_csv("housing.csv") 

    # Splitting input and output
    x_train = data.loc[:, data.columns != output_label]
    y_train = data.loc[:, [output_label]]

    # Training
    # This example trains on the whole available dataset. 
    # You probably want to separate some held-out data 
    # to make sure the model isn't overfitting
    regressor = Regressor(x_train, nb_epoch = 1000)
    regressor.fit(x_train, y_train)
    save_regressor(regressor)

    # # Error
    error = regressor.score(x_train, y_train)
    print(f"\nRegressor error: {error}\n")


if __name__ == "__main__":
    example_main()

