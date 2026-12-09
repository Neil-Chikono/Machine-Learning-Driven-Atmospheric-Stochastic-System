# Machine-Learning-Driven-Atmospheric-Stochastic-System
A machine learning model classifies atmospheric regimes to influence particle movements in a Monte Carlo Simulation using k-means clustering

<img width="2280" height="1416" alt="Screenshot 2026-12-08 at 19 07 55" src="https://github.com/user-attachments/assets/773deb14-9855-4f9b-8be2-0d871cf4ca2c" />

 Using K-means clustering an unsupervised machine learning algorithm identifies different regimes in the weather. Wind speed, wind gust and temperature are combined into a multidimensional dataset and standardised using StandardScaler before being processed by K-means model. 

The algorithm groups weather samples into three clusters based on their statistical similarities and calculates a centroid representing the characteristic environmental conditions of each cluster. As the simulation progresses through successive hourly weather samples, the corresponding cluster is identified, and its centroid values are used to determine the drift and volatility of the Monte Carlo simulation. These parameters are further modulated through two Arduino-connected potentiometers. 
