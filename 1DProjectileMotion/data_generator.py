import numpy as np
import pandas as pd
import os
np.random.seed(42)

def projectile(t,h0,v0,g):
    return h0 + v0*t - 0.5*g*t**2

def generate_data(v0,h0,t_min,t_max,N=100,g=9.8,noise=0.3):
    os.makedirs('./basics/data',exist_ok=True)
    file_path = './basics/data/data.csv'
    t_data = np.linspace(t_min,t_max,N)
    data_exact = projectile(t_data,h0,v0,g)
    y = data_exact + noise*np.random.randn(N)

    data = {'t':t_data,'y':y}
    df = pd.DataFrame(data)
    df.to_csv(file_path,index=False)
    return file_path



