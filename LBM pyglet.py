import pyglet
import numpy as np
import colorsys

grid_width = 300
grid_height = 300

cell_size = 2

SCREEN_WIDTH = cell_size*grid_width
SCREEN_HEIGHT = cell_size*grid_height

grid_temp = np.zeros((grid_width, grid_height), dtype=np.float32)
grid_temp.fill(0.2)

win = pyglet.window.Window(SCREEN_WIDTH, SCREEN_HEIGHT, caption = "Heat Transfer")

def temp_to_colour(temp):
    hue = (1-temp)*0.66
    r, g, b = colorsys.hsv_to_rgb(hue, 1, 1)
    return (int(r*255), int(g*255), int(b*255))

LUT_SIZE = 256
color_lut = np.array(
    [temp_to_colour(i/(LUT_SIZE-1)) for i in range(LUT_SIZE)],
    dtype=np.uint8
)

# batch1 = pyglet.graphics.Batch()
# sprites = []
# for i in range(grid_width):
#     column = []
#     for j in range(grid_height):
#         column.append(pyglet.shapes.Rectangle(i*cell_size, j*cell_size, cell_size, cell_size, color=temp_to_colour(grid_temp[i][j]), batch=batch1))
#     sprites.append(column)

img = pyglet.image.ImageData(
    grid_width,
    grid_height,
    'RGB',
    bytes(grid_width * grid_height * 3)
)
sprite = pyglet.sprite.Sprite(img, x=0, y=0)
sprite.scale = cell_size

pixel_buffer = np.zeros((grid_height, grid_width, 3), dtype=np.uint8)



dt = 0.005

@win.event
def on_draw():
    win.clear()
    #batch1.draw()
    sprite.draw()

def get_avg_temp(i,j):
    avg = 0
    for x in range(i-1, i+2):
        for y in range(j-1, j+2):
            if not ( x==i and y== j):
                if x in range(grid_width) and y in  range(grid_height):
                    avg += grid_temp[x][y]
    return avg/8

velocity_matrix = np.zeros((grid_width, grid_height, 9), dtype=np.float32) # f_i matrix or F_matrix
c_i = np.array([(0,0), (0,1), (1,0), (0,-1), (-1,0), (-1,-1), (1,1), (-1,1), (1,-1)])
c_matrix = np.broadcast_to(c_i, (grid_width, grid_height, 9,2))

def get_density():
    return velocity_matrix.sum(axis=2)

def get_velocity(density):
    u = np.zeros((grid_width, grid_height, 2), dtype=np.float32)
    return (velocity_matrix[:,:,:,np.newaxis]*c_matrix).sum(axis=2)/(density[:,:,np.newaxis]+1e-10)

speed_sound = np.sqrt(1/3)
tau = 1.2 #relaxation time
w_i = np.array([4/9, 1/9,1/9,1/9,1/9,1/36,1/36,1/36,1/36])
def get_fstar(u_matrix, density_matrix):
    ci_u = (c_matrix*u_matrix[:,:,np.newaxis,:]).sum(axis=3)
    u_u = (u_matrix[:,:,np.newaxis,:]*u_matrix[:,:,np.newaxis,:]).sum(axis=3)
    feq = w_i[np.newaxis, np.newaxis, :]*density_matrix[:,:,np.newaxis]*(np.ones((grid_width, grid_height,9)) +ci_u/speed_sound**2 + ci_u*ci_u/(2*speed_sound**4) - u_u/(2*speed_sound**2))
    # feq(i) = wi*p*(1+ci.u/c^2 + (ci.u)^2/2c&4 - u.u/2c^2)

    return velocity_matrix*(1-1/tau) + feq/tau

def streaming_step(fstar_matrix):
    temp = np.empty_like(fstar_matrix)
    for i in range(9):
        temp[:,:,i] = np.roll(fstar_matrix[:,:,i], c_i[i], axis=(0,1))
    return temp

velocity_matrix.fill(0.001)
time = 0
def update(dt):
    global grid_temp, velocity_matrix, time
    # velocity_matrix[:,grid_height-1, :] = 0
    # velocity_matrix[:,0, :] = 0
    # velocity_matrix[grid_width-1,:, :] = 0
    # velocity_matrix[0,:, :] = 0
    velocity_matrix[grid_width-1,:, :] = 0
    velocity_matrix[0,:, :] = 0.005
    print("Processing")
    time+=dt
    velocity_matrix[grid_width//2-2:grid_width//2+2,grid_height//2-2:grid_height//2+2:,:]+=  0.0004+0.0012*np.sin(1.2*time)
    density_matrix = get_density()
    u_matrix = get_velocity(density_matrix)
    fstar_matrix = get_fstar(u_matrix=u_matrix, density_matrix=density_matrix)
    velocity_matrix = streaming_step(fstar_matrix=fstar_matrix)
    velocity_matrix = np.clip(velocity_matrix, 0.0,0.01)
    
    pixel_buffer = color_lut[((velocity_matrix.sum(axis=2)/0.09)*(LUT_SIZE-1)).astype(np.int32)].transpose(1,0,2)
    print(pixel_buffer[0][0])
    img.set_data('RGB', grid_width*3, pixel_buffer.tobytes())
    sprite.image = img
if __name__ == "__main__":
    pyglet.clock.schedule_interval(update, dt)
    pyglet.app.run()