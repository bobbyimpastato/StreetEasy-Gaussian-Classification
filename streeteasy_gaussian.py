# Start coding from here
import csv
import random
import copy
import matplotlib.pyplot as plot
import numpy as np
import math

random.seed(101)

#Collected from Streeteasy, 1 bedroom units in Upper West Side sold from 2022-2025
print("Loading data from streeteasy_data.csv...")

myfile = "streeteasy_data.csv"

with open(myfile, newline='', encoding = "utf-8") as file:
    reader = csv.reader(file)
    header = next(reader)
    rows = list(reader)

mydata = rows.copy()
training_data = []
test_data = []

#Split 80/20 training
training_size = 210

for i in range(training_size):
    current = random.randrange(len(mydata))
    training_data.append(mydata[current])
    del mydata[current]


print("After random selection, legnth of training_data is", len(training_data))
test_data = mydata.copy()
print("The remaining length for the test data is", len(test_data))


print("Creating a plot of the training data...")
prices = []
num_amenities = []
doorman = []
for row in training_data:
    price = float(row[2])
    prices.append(price)
    num_amen = int(row[3])
    num_amenities.append(num_amen)
    has_doorman = 0
    has_doorman = int(row[4])
    doorman.append(has_doorman)


plot.figure(figsize=(15,7))

colors = []
for d in doorman:
    if d == 1:
        colors.append("red")
    else:
        colors.append("blue")


plot.scatter(num_amenities, prices, c=colors, marker="o")
plot.xlabel("Number of Amenities")
plot.ylabel("Listing Price (in $100,000s)")
plot.title("StreetEasy Training Data")
plot.scatter([],[],color="red", label="has_doorman")
plot.scatter([],[],color="blue", label="no_doorman")
plot.legend()
plot.savefig("training_data_plot.png", dpi=300, bbox_inches="tight")
plot.show()

#Now we will compute the priors for the training data ...
count_yes_doorman = 0
count_no_doorman = 0
for item in doorman:
    if item == 0:
        count_no_doorman += 1
    if item == 1:
        count_yes_doorman += 1
print("count_no_doorman is:", count_no_doorman)
print("count_yes_doorman is:", count_yes_doorman)

p_no_doorman = count_no_doorman / 210
p_yes_doorman = count_yes_doorman / 210

print("P(yes doorman):", p_yes_doorman)
print("P(no doorman):", p_no_doorman)

#Now we will build a feature matrix and label vector from the training data
X_train = [] #This will be [num_amenities, price]
y_train = [] #This will be the labels of 0=no_doorman 1=yes_doorman

for row in training_data:
    price = float(row[2])
    num_amen = float(row[3])
    label = int(row[4])
    X_train.append([num_amen, price])
    y_train.append(label)

#Transform these into NumPy arrays
X_train = np.array(X_train, dtype=float)
y_train = np.array(y_train, dtype=int)

#Next I need to get the mean vector and covariance matrix for each class
#To do this we need to separate the data by each class ...
#This will give us the values from x_train that are associated with having a doorman
x_yes_doorman = X_train[y_train == 1]

#this will give us the values from x_train that are associated with NOT having a doorman
x_no_doorman = X_train[y_train == 0]

#No we can compute the means for each class ...
#Compute the mean for yes doorman...
total_yes_amen = 0
total_yes_price = 0
num_yes_doorman = len(x_yes_doorman)

for item in x_yes_doorman:
    total_yes_amen += item[0]
    total_yes_price+= item[1]

mean_yes_amen = total_yes_amen / num_yes_doorman
mean_yes_price = total_yes_price / num_yes_doorman

print("mean yes amenities is:", mean_yes_amen)
print("mean yes price is:", mean_yes_price)

#Compute the mean for no doorman...
total_no_amen = 0
total_no_price = 0
num_no_doorman = len(x_no_doorman)

for item in x_no_doorman:
    total_no_amen += item[0]
    total_no_price+= item[1]

mean_no_amen = total_no_amen / num_no_doorman
mean_no_price = total_no_price / num_no_doorman

print("mean no amenities is:", mean_no_amen)
print("mean no price is:", mean_no_price)

#I will now convert these to a vector using np.array
mean_yes = np.array([mean_yes_amen, mean_yes_price])
mean_no = np.array([mean_no_amen, mean_no_price])

print("mean yes vector:", mean_yes)
print("mean no vector", mean_no)

#Now I will compute the covariance
#subtract mean vector from each class
yes_doorman_difference = x_yes_doorman - mean_yes
no_doorman_difference = x_no_doorman - mean_no

yes_size = len(yes_doorman_difference)
no_size = len(no_doorman_difference)

covar_yes_doorman = np.dot(yes_doorman_difference.T, yes_doorman_difference) / (yes_size - 1)
covar_no_doorman = np.dot(no_doorman_difference.T, no_doorman_difference) / (no_size - 1)

print("covar_yes_doorman", covar_yes_doorman)
print("covar_no_doorman", covar_no_doorman)


#Now we will create the multivariate Gaussian class conditional density function,
#which we can call to determine the probabilities (likelihood) for a given apartment x
def gaussian_function(x, mean, covar):
    #2 features
    determinent = np.linalg.det(covar)
    inv = np.linalg.inv(covar)
    differencevector = x - mean

    #since there are 2 features the constant is 1 over the square root of ... (2pi squared) x (determinent)
    normalization = 1/(math.sqrt(((2 * math.pi)**2)*determinent))

    exponent_term = -0.5 * np.dot(np.dot(differencevector.T, inv), differencevector)

    #normalization * e ^ (exponent) ... we will do this for all x's

    return normalization * math.exp(exponent_term)

#Now that we have the gausssian function, we can compute the likehihoods for our test data
#Before we do that I need to make them np arrays...
X_testdata = []
y_testdata = []
for sample in test_data:
    price = float(sample[2])
    num_amen = float(sample[3])
    label = int(sample[4])
    X_testdata.append([num_amen, price])
    y_testdata.append(label)

X_testdata = np.array(X_testdata, dtype=float)
y_testdata = np.array(y_testdata, dtype=int)

#Now we can loop through the samples in the test data, and use the above function to calcuate the likelihoods...
#Then we can calcuate the posterior probability of each class (yes_doorman, no_doorman)....
#and then finally our prediction for the sample will be whichever probability is higher

test_results=[]

for i in range(0,len(X_testdata)):
    x = X_testdata[i] #this is the current sample which we will insert
    #use the sample,mean, and covar as inputs to the gaussian function
    likelihood_yes_doorman = gaussian_function(x,mean_yes, covar_yes_doorman)
    likelihood_no_doorman = gaussian_function(x,mean_no, covar_no_doorman)

    #now calcuate the posterior probability of each class...
    posterior_yes_doorman = likelihood_yes_doorman * p_yes_doorman
    posterior_no_doorman = likelihood_no_doorman * p_no_doorman

    #Now determine what the prediction is... which is whatever posterior is greater
    sample_prediction = 0
    if posterior_yes_doorman > posterior_no_doorman:
        sample_prediction = 1
    else:
        sample_prediction = 0

    #now add that prediction to our test results list
    test_results.append(sample_prediction)

#Now that we have our test results, we can comapre these with the actual classifications and see how accurate we are

correct_predictions = 0

total_samples = len(y_testdata)

for i in range(0,total_samples):
    #check if the prediction is the same as actual
    if test_results[i] == y_testdata[i]:
        correct_predictions+= 1

correctness = correct_predictions / total_samples
print(f"We have correctly predicted {correct_predictions} out of the total {total_samples}")
print(f"This gives us a correctness of: {correctness}")


#Now we are going to create a plot of the decison boundary
#get the range for the plot
amen_min = 9999
for row in X_train:
    current = row[0]
    if current < amen_min:
        amen_min = current

amen_max = -9999
for row in X_train:
    current = row[0]
    if current > amen_max:
        amen_max = current

price_min = 9999
for row in X_train:
    current = row[1]
    if current < price_min:
        price_min = current


price_max = -9999
for row in X_train:
    current = row[1]
    if current > price_max:
        price_max = current

print("amen_min is:",amen_min)
print("amen_max is:",amen_max)
print("price_min is:",price_min)
print("price_max is:",price_max)

#Now we make a grid of fake points, and classify them using the gaussian function as if they are test samples

fp_predictions = []
for amen in range(int(amen_min), int(amen_max)):
    for price in range(int(price_min), int(price_max)):

        fake_point = np.array([float(amen), float(price)])

        likelihood_yes_doorman = gaussian_function(fake_point,mean_yes, covar_yes_doorman)
        likelihood_no_doorman = gaussian_function(fake_point,mean_no, covar_no_doorman)

        #now calcuate the posterior probability of each class...
        posterior_yes_doorman = likelihood_yes_doorman * p_yes_doorman
        posterior_no_doorman = likelihood_no_doorman * p_no_doorman

        #Now determine what the prediction is... which is whatever posterior is greater
        fakepoint_prediction = 0
        if posterior_yes_doorman > posterior_no_doorman:
            fakepoint_prediction = 1
        else:
            fakepoint_prediction = 0

        fp_predictions.append([amen,price,fakepoint_prediction])

#Now we will plot these fake points to see the decision boundary

for item in fp_predictions:
    amen = item[0]
    price = item[1]
    prediction = item[2]

    if prediction == 1:
        plot.scatter(amen,price,color="red",alpha=1,s=5)
    else:
        plot.scatter(amen,price,color="blue",alpha=1,s=5)


plot.xlabel("Number of Amenities")
plot.ylabel("Listing Price (in $100,000s)")
plot.title("Decision boundary")
plot.scatter([],[],color="red", label="has_doorman")
plot.scatter([],[],color="blue", label="no_doorman")
plot.legend()
plot.savefig("decision_boundary.png", dpi=300, bbox_inches="tight")
plot.show()


#Correctly predicted 48 out of the 59 test samples, which is an accuracy of 81.35%