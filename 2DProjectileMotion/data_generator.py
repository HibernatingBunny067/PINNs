import numpy as np
import pandas as pd
import os
np.random.seed(42)

def two_dimensional_projectile(t,x0,y0,vx,vy,g):
    x = x0 + vx*t
    y = y0 + vy*t - 0.5*g*(t**2)
    return x,y 
    
def generate_data(v0,theta,x0,y0,t_min,t_max,N=100,g=9.8,noise=0.3):
    os.makedirs('./2DProjectileMotion/data',exist_ok=True)
    file_path = './2DProjectileMotion/data/data.csv'
    theta = np.deg2rad(theta)
    v0x = v0*np.cos(theta)
    v0y = v0*np.sin(theta)
    t_data = np.linspace(t_min,t_max,N)
    x,y = two_dimensional_projectile(t_data,x0,y0,v0x,v0y,g)

    x_noisy = x + noise * np.random.randn(N)
    y_noisy = y + noise * np.random.randn(N)

    data = {'t':t_data,'x':x_noisy,'y':y_noisy}

    df = pd.DataFrame(data)
    df.to_csv(file_path,index=False)
    return file_path


