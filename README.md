# EECE-690
# baseline code using the phase quantities 
# same is applied to the other set of features (sequence, delta phase, and delta sequence)+(line parameters)(29 features each, to test which generalize better)
# sweeping to find best L2 regularization coeffecient
# plotting training vs. validation loss to choose the right number of iterations and prevent overfitting
# plotting loss vs epochs and testing different Activation functions to check whish is performing better
# I am using for the baseline model the multinomial cross entropy loss and linear regression is solving the closed form equation (matrix is full rank)
# Step 1: run the data generation to create the data used/ Change directory to locate the excel file/ the code has 2 modes of operation you can start by the testing mode to check if everything is working well, then set test mode=false and generate all the data needed
# Step 2: use the baseline line code to train the model using different set of features 
# I split data 75% for training 10% for validation and 15 % for testing and after confirming at same network we retrained on the 100 % and tested on completed different networks
# zero shot on 2 different networks test 1 and test 2
# try baseline model and than ANN and PCA ANN on the held out --> test 1-->test 2
# .py files are uploaded containing all function that were imported so used to run cells on google colab.
# test networks 1 and 2 are also uploaded
