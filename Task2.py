import torch
import numpy as np
import matplotlib . pyplot as plt


device = torch.device ( 'cuda' if torch.cuda.is_available () else 'cpu')

#zoom and resolution
# x_center, y_center = -0.743643887037158704752191506114774, 0.131825904205311970493132056385139
# width = 0.005

# Y , X = np.mgrid [ -1.3:1.3:0.005 , -2:1:0.005]

# step = width / 1000.0 

# Y, X = np.mgrid[
#     (y_center - width): (y_center + width): step,
#     (x_center - width): (x_center + width): step,
# ]

#julia
Y, X = np.mgrid[-1.5:1.5:0.005, -1.5:1.5:0.005]
x = torch.Tensor ( X )
y = torch.Tensor ( Y )
z = torch.complex (x , y ) # important !
# zs=z.clone()

#julia
zs = torch.complex(x, y)

# ns = torch.zeros_like ( z )

#julia
ns = torch.zeros_like(zs)
z = z.to (device)

c = torch.complex(torch.tensor(-0.7), torch.tensor(0.27015))
zs = zs.to (device)
c = c.to(device)
ns = ns.to(device)

#iteration can be change to 500
for i in range (500) :
# Compute the new values of z : z ^2 + x
    # zs_ = zs * zs + z
    #julia
    zs_ = zs * zs + c
    # Have we diverged with this new value ?
    not_diverged = torch.abs ( zs_ ) < 4.0
    # Update variables to compute
    ns += not_diverged
    zs = zs_

#
# fig = plt.figure(figsize=(12, 12))
fig = plt.figure ( figsize =(16 ,10) )
def processFractal ( a ) :
    #color scaling adjusted 50.0
    a_cyclic = (6.28* a /20.0) . reshape ( list ( a . shape ) +[1])
    img = np . concatenate ([10+20* np . cos ( a_cyclic ) ,
    30+50* np . sin ( a_cyclic ) ,
    155 -80* np . cos ( a_cyclic ) ] , 2)
    img [ a == a.max()] = 0
    a = img
    a = np . uint8 (np.clip (a , 0 , 255) )
    return a
plt . imshow (processFractal(ns.cpu().numpy()))
plt . tight_layout ( pad =0)
plt . show ()