# Introduction to Machine Learning Coursework 2

## How to run:
Firstly, you will need to set up your own virtual environment to have the packages used in the repo. Afterwards you will need a python3 or similar to execute the scripts

### Setting up your own virtual environment
You will need to run the list of commands based on the machine you are using:

#### Unix based machine
```$ cd your_project_directory```
```$ python3 -m venv venv```
```$ source venv/bin/activate```
```(venv) $ pip install --upgrade pip```
```(venv) $ pip install -r requirements.txt```
Afterwards you will need to activate this environment to proceed. (No further details on activating the enironment since they vary)


#### DoC lab machine
```$ source /vol/lab/ml/intro2ml/bin/activate```

### Running the scripts
You can run the script for part 1 by writing:
```python3 part1_nn_lib.py```

For the part 2, you can set off 2 flags:
You can run the script for part 1 by writing:
```--hps`` : If you want for the script to perform hyperparameter search
```--plot`` : If you want to plot graphs for hyperparameter tuning
Without setting up these flags, the default value for both of them will be False. You can run the script for part 2 by writing:
```python3 part2_house_value_regression {--hps} {--plot}.py```