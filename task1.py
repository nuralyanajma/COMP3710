import torch
import numpy as np

device = torch.device ( 'cuda' if torch. cuda.is_available () else ' cpu ')

print ( " PyTorch Version : " , torch . __version__ )

X , Y = np.mgrid [ -4.0:4:0.01 , -4.0:4:0.01]
x = torch.Tensor ( X )
y = torch.Tensor ( Y )
x = x.to ( device )
y = y.to ( device )
# z = torch.exp ( -( x **2+ y **2) /2.0)

# 1.3
# z = torch.sin(2.0 * (x + y))

#Gabor filter
z = torch.exp(-(x**2 + y**2) / 2.0) * torch.sin(2.0 * (x + y))


import matplotlib . pyplot as plt
plt.imshow (z.cpu().numpy()) 
plt.tight_layout ()
plt.show ()