import numpy as np
import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation
import serial
import time 


from sklearn.cluster import KMeans 
from sklearn.preprocessing import StandardScaler



#import Weather API 

import requests

url = "https://api.open-meteo.com/v1/forecast"

params = {
"latitude": 51.51,
    "longitude": -0.13,
    "hourly": "wind_speed_10m,wind_gusts_10m,wind_direction_10m,temperature_2m",
    "forecast_days": 7,
    "wind_speed_unit": "ms",
    "timezone": "Europe/London"

}

#proccess API data 

response = requests.get(url, params=params, timeout=10)
response.raise_for_status()

data = response.json()["hourly"] 

wind = np.array(data["wind_speed_10m"])
gusts = np.array(data["wind_gusts_10m"])
direction = np.array(data["wind_direction_10m"])
temperature = np.array(data["temperature_2m"])
timestamps = data["time"]

weather_features = np.column_stack(
    (wind, gusts, temperature)
)


#train model 


scaler = StandardScaler()

scaled_features = scaler.fit_transform(weather_features)

model = KMeans (
    n_clusters=3,
    random_state=42,
    n_init=10

)

clusters = model.fit_predict(scaled_features)

centres = scaler.inverse_transform(model.cluster_centers_)

wind_factor = 1.0
gust_factor = 1.0

#initalising varibles

particles = 10000
steps = 1000

dt = 0.01

mu = 0.2
sigma = 0.5



X = np.zeros(particles)

history = [X[:100].copy()]

time_axis = [0]

current_time = 0 


theoretical_mean = 0
theoretical_variance = 0



# Connect to Arduino
arduino = serial.Serial(
    "/dev/cu.usbmodem143201",
    115200,
    timeout=1
)

time.sleep(2)


def update(frame):

    global X, current_time, mu, sigma, theoretical_mean, theoretical_variance, wind_factor, gust_factor

    #calculate weather index and retrive api data for dashboard

    weather_index = (frame // 100) % len(wind)

   

    weather_text.set_text(
    f"Wind Speed: {wind[weather_index]:.2f} m/s | "
    f"Gust Speed: {gusts[weather_index]:.2f} m/s | "
    f"Temperature: {temperature[weather_index]:.2f} °C\n"
    f"Wind Direction: {direction[weather_index]:.1f}° | "
    f"Time: {timestamps[weather_index]}"
)

    if arduino.in_waiting > 0:
        data = arduino.readline().decode("utf-8").strip()

        values = data.split(",")

        try:
            pot1 = int(values[0])
            pot2 = int(values[1])

            wind_factor = np.interp(pot1, [0, 1023], [0, 2.0])

            gust_factor = np.interp(pot2, [0, 1023], [0, 2.0])

        except (ValueError, IndexError):
            pass

   
    cluster = clusters[weather_index]

    cluster_wind = centres[cluster, 0]
    cluster_gust = centres[cluster, 1]

    mu = cluster_wind * 0.1 * wind_factor

    sigma = 0.5 + (
    0.1 * max(0, cluster_gust - cluster_wind)
) * gust_factor


    z = np.random.normal(0, 1, particles)

    dx = mu * dt + sigma * np.sqrt(dt) * z

        





    #contains all the current postions of all 10,000 particles 

    X += dx  

    #mean averages for monte carlo

    mean = np.mean(X)

    variance = np.var(X)

    std = np.std(X)

    current_time += dt


    theoretical_mean += mu * dt
    theoretical_variance += sigma**2 * dt

    time_axis.append(current_time)


    #histroy contains the postion all the trajectories of the first 100 particles

    history.append(X[:100].copy())

    if len(history) > 1000:
        history.pop(0)
        time_axis.pop(0)

    postions = np.array(history)


    for i, line in enumerate(lines):
        line.set_data(time_axis, postions[:, i])

    ax.set_xlim(
    max(0, current_time - 1000 * dt),
    max(1000 * dt, current_time)
)
    
    #update text display
    stats_text.set_text(
        f"Mean: {mean:.4f} | "
        f"Variance: {variance:.4f} | "
        f"STD: {std:.4f} | "
        f"Theoretical Mean: {theoretical_mean:.4f} | "
        f"Theoretical Variance: {theoretical_variance:.4f} | "
)
    cluster_temperature = centres[cluster, 2]

    cluster_population = np.sum(clusters == cluster)

    ml_text.set_text(
        f"Cluster: {cluster} | "
        f"Cluster Wind: {cluster_wind:.2f} m/s | "
        f"Cluster Gust: {cluster_gust:.2f} m/s\n"
        f"Cluster Temp: {cluster_temperature:.2f} °C | "
        f"Population: {cluster_population} | "
        f"Inertia: {model.inertia_:.2f}"
)

    return lines + [stats_text, weather_text,  ml_text]



#animation 

fig, ax = plt.subplots(figsize=(10, 6)) 
ax.set_xlim(0, steps * dt)
ax.set_ylim(-20, 20)

ax.set_title("Machine-Learning-Driven-Atmospheric-Stochastic-System")
ax.set_xlabel("Time")
ax.set_ylabel("Particle Position")

fig.subplots_adjust(bottom=0.35)

# Statistical analysis
stats_text = fig.text(
    0.5, 0.20, "",
    ha="center",
    fontsize=12
)

# Weather API data
weather_text = fig.text(
    0.5, 0.12, "",
    ha="center",
    fontsize=10
)

# Machine learning data
ml_text = fig.text(
    0.5, 0.04, "",
    ha="center",
    fontsize=10
)


#trajectories 


lines = []

for i in range(100):
    line, = ax.plot([], [], alpha=0.3, linewidth=0.8)
    lines.append(line)



ani = FuncAnimation(
    fig,
    update,
    interval=50,
    cache_frame_data=False
)



plt.show()
