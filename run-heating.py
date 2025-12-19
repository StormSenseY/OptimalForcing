import os
import numpy as np
import xarray as xr
import onnx
import onnxruntime as ort
from datetime import datetime, timedelta

def nc2npy_sfc(filepath):
    ds1 = xr.open_dataset(filepath)
    msl = ds1.msl
    u10 = ds1.u10
    v10 = ds1.v10
    t2m = ds1.t2m
    surface_data = np.zeros((4, 721, 1440), dtype=np.float32)
    surface_data[0] = msl.astype(np.float32)
    surface_data[1] = u10.astype(np.float32)
    surface_data[2] = v10.astype(np.float32)
    surface_data[3] = t2m.astype(np.float32)
    return surface_data.astype(np.float32)

def nc2npy_pl(filepath):
    ds = xr.open_dataset(filepath)
    z = ds.z
    q = ds.q
    t = ds.t
    u = ds.u
    v = ds.v
    upper_data = np.zeros((5, 13, 721, 1440), dtype=np.float32)
    upper_data[0] = z.astype(np.float32)
    upper_data[1] = q.astype(np.float32)
    upper_data[2] = t.astype(np.float32)
    upper_data[3] = u.astype(np.float32)
    upper_data[4] = v.astype(np.float32)
    return upper_data.astype(np.float32)

def save_sfc(savepath, savedata):
    lat = np.arange(90, -90.25, -0.25)
    lon = np.arange(0, 360, 0.25)
    msl = savedata[0,:]
    u10 = savedata[1,:]
    v10 = savedata[2,:]
    t2m = savedata[3,:]
    ds_sfc = xr.Dataset({'msl': (['latitude', 'longitude'], msl),
                        'u10': (['latitude', 'longitude'], u10),
                        'v10': (['latitude', 'longitude'], v10),
                        't2m': (['latitude', 'longitude'], t2m),},
                    coords={'longitude': lon, 'latitude': lat})
    ds_sfc.attrs['description'] = 'Pangu output save in the same format as ERA5'
    ds_sfc['msl'].attrs['units'] = 'Pa'
    ds_sfc['msl'].attrs['long_name'] = 'Mean sea level pressure'
    ds_sfc['msl'].attrs['standard_name'] = 'air_pressure_at_mean_sea_level'
    ds_sfc['u10'].attrs['units'] = 'm s**-1'
    ds_sfc['u10'].attrs['long_name'] = '10 metre U wind component'
    ds_sfc['v10'].attrs['units'] = 'm s**-1'
    ds_sfc['v10'].attrs['long_name'] = '10 metre V wind component'
    ds_sfc['t2m'].attrs['units'] = 'K'
    ds_sfc['t2m'].attrs['long_name'] = '2 metre temperature'
    ds_sfc.to_netcdf(savepath+'.nc')
    return

def save_pl(savepath, savedata):
    lat = np.arange(90, -90.25, -0.25)
    lon = np.arange(0, 360, 0.25)
    lev = np.array([1000, 925, 850, 700, 600, 500, 400, 300, 250, 200, 150, 100, 50])
    z = savedata[0,:]
    q = savedata[1,:]
    t = savedata[2,:]
    u = savedata[3,:]
    v = savedata[4,:]
    ds_pl = xr.Dataset({'z': (['level', 'latitude', 'longitude'], z),
                        'q': (['level', 'latitude', 'longitude'], q),
                        't': (['level', 'latitude', 'longitude'], t),
                        'u': (['level', 'latitude', 'longitude'], u),
                        'v': (['level', 'latitude', 'longitude'], v),},
                    coords={'longitude': lon, 'latitude': lat, 'level': lev})
    ds_pl.attrs['description'] = 'Pangu output save in the same format as ERA5'
    ds_pl['z'].attrs['units'] = 'm**2 s**-2'
    ds_pl['z'].attrs['long_name'] = 'Geopotential'
    ds_pl['q'].attrs['units'] = 'kg kg**-1'
    ds_pl['q'].attrs['long_name'] = 'Specific humidity'
    ds_pl['t'].attrs['units'] = 'K'
    ds_pl['t'].attrs['long_name'] = 'Temperature'
    ds_pl['t'].attrs['standard_name'] = 'air_temperature'
    ds_pl['u'].attrs['units'] = 'm s**-1'
    ds_pl['u'].attrs['long_name'] = 'U component of wind'
    ds_pl['u'].attrs['standard_name'] = 'eastward_wind'
    ds_pl['v'].attrs['units'] = 'm s**-1'
    ds_pl['v'].attrs['long_name'] = 'V component of wind'
    ds_pl['v'].attrs['standard_name'] = 'northward_wind'
    ds_pl.to_netcdf(savepath+'.nc')
    return

def pangu_heating(test_name, heat):
    ###################################################
    use_GPU = True      # Use GPU or CPU

    date_time = datetime(
        year=1,
        month=1,
        day=1,
        hour=0,
        minute=0)

    date_time_final = datetime(
        year=1,
        month=1,
        day=21,
        hour=0,
        minute=0)

    initial_field_upper = "JJA_T00mean_pl.nc"
    initial_field_surface = "JJA_T00mean_sfc.nc"

    ###################################################
    forecast_dir = os.path.join(os.getcwd(), "input")

    final_result_dir = os.path.join(
        os.path.join(os.getcwd(), ("outputs7000heat_vsin")),
        test_name
    )
    os.makedirs(final_result_dir, exist_ok=True)

    model_24 = r'/cpfs01/projects-HDD/cfff-4a8d9af84f66_HDD/hyb_23213020008/Pangu/models/pangu_weather_24.onnx' # 24h
    model_6 = r'/cpfs01/projects-HDD/cfff-4a8d9af84f66_HDD/hyb_23213020008/Pangu/models/pangu_weather_6.onnx' # 6h
    model_3 = r'/cpfs01/projects-HDD/cfff-4a8d9af84f66_HDD/hyb_23213020008/Pangu/models/pangu_weather_3.onnx' # 3h
    model_1 = r'/cpfs01/projects-HDD/cfff-4a8d9af84f66_HDD/hyb_23213020008/Pangu/models/pangu_weather_1.onnx' # 1h

    time_difference_in_hour = (date_time_final - date_time).total_seconds() / 3600
    current_date_time = date_time
    last_date_time = None
    model_used = None
    start = True
    ort_session = None
    jump = False
    while time_difference_in_hour >= 1:
        print(f"There are {int(time_difference_in_hour)} hours left")
        last_model = model_used
        if time_difference_in_hour >= 24:
            model_used = model_24
            time_difference_in_hour -= 24
            current_date_time += timedelta(hours=24)
            print("Use 24h model")
        elif time_difference_in_hour >= 6:
            model_used = model_6
            time_difference_in_hour -= 6
            current_date_time += timedelta(hours=6)
            print("Use 6h model")
        elif time_difference_in_hour >= 3:
            model_used = model_3
            time_difference_in_hour -= 3
            current_date_time += timedelta(hours=3)
            print("Use 3h model")
        elif time_difference_in_hour >= 1:
            model_used = model_1
            time_difference_in_hour -= 1
            current_date_time += timedelta(hours=1)
            print("Use 1h model")
        if model_used == last_model:
            jump = True
        else:
            jump = False

        if not jump:
            # Load the model
            model = onnx.load(model_used)

            # Set the behavier of onnxruntime
            options = ort.SessionOptions()
            options.enable_cpu_mem_arena=False
            options.enable_mem_pattern = False
            options.enable_mem_reuse = False
            # Increase the number for faster inference and more memory consumption
            options.intra_op_num_threads = 1     #if use gpu =1

            # Set the behavier of cuda provider
            cuda_provider_options = {'arena_extend_strategy': 'kSameAsRequested'}

            # Initialize onnxruntime session for Pangu-Weather Models
            if use_GPU:
                ort_session = ort.InferenceSession(model_used, sess_options=options, providers=[('CUDAExecutionProvider', cuda_provider_options)])
            else:
                ort_session = ort.InferenceSession(model_used, sess_options=options, providers=['CPUExecutionProvider'])

        input0 = None
        input0_surface = None

        if start:
            i = 0
            print("Calculate dx before starting the run")
            input0 = nc2npy_pl(os.path.join(forecast_dir, initial_field_upper))
            input0_surface = nc2npy_sfc(os.path.join(forecast_dir, initial_field_surface))
            x_bar = nc2npy_pl(os.path.join(forecast_dir, initial_field_upper))
            x_bar_surface = nc2npy_sfc(os.path.join(forecast_dir, initial_field_surface))

            N_x_bar, N_x_bar_surface = ort_session.run(None, {'input':input0, 'input_surface':input0_surface})
            dx = N_x_bar - x_bar
            dx_surface = N_x_bar_surface - x_bar_surface
            save_pl(os.path.join(final_result_dir, 'dx_upper_' + f"{i:03}"), dx)
            save_sfc(os.path.join(final_result_dir, 'dx_surface_' + f"{i:03}"), dx_surface)

            # 制作 f
            f = np.zeros_like(input0)
            f[2,:] = heat
            i = i + 1

        else:
            i = i + 1
            input0 = output1
            input0_surface = output1_surface

        print("Start running")
        N_x_t, N_x_t_surface = ort_session.run(None, {'input':(input0+f), 'input_surface':input0_surface})

        output1 = N_x_t - dx
        output1_surface = N_x_t_surface - dx_surface

        # Save the results
        print(test_name + f"Save output {i:03}")
        save_pl(os.path.join(final_result_dir, 'output_upper_' + f"{i:03}"), output1)
        save_sfc(os.path.join(final_result_dir, 'output_surface_' + f"{i:03}"), output1_surface)
        last_date_time = current_date_time
        start = False

    print(test_name + "Done")
    return


def GC(r,d):
        x = np.abs(r)
        if 0 <= x <= d/2:
            y = -8*(x/d)**5 + 8*(x/d)**4 + 5*(x/d)**3 - 20/3*(x/d)**2 + 1
        elif d/2 < x <= d:
            y = 8/3*(x/d)**5 - 8*(x/d)**4 + 5*(x/d)**3 + 20/3*(x/d)**2 -10*(x/d) + 4 - 1/3*(d/x)
        elif x > d:
            y = 0
        return y

def makeheat(center_lat, center_lon, test_name):
    lat = np.arange(90, -90.25, -0.25)
    lon = np.arange(0, 360, 0.25)
    lev = np.array([1000, 925, 850, 700, 600, 500, 400, 300, 250, 200, 150, 100, 50])
    v = np.array([0.17689028,0.38951827,0.58297948,0.87573494,0.97855649,0.99604984,0.92668961,0.77652386,0.674983,0.55864677,0.4300652,0.29205677,0.14764656])

    # 创建新的数据集，包含经度、纬度和层级维度
    ds_heat = xr.Dataset({'heat': (['level', 'latitude', 'longitude'], np.zeros((len(lev), len(lat), len(lon))))},
                        coords={'longitude': lon, 'latitude': lat, 'level': lev})
    heat = ds_heat['heat']    # 以上操作仅为简便格点和经纬度对应关系的操作

    heat_max = 0.3
    d = 7000
    x_y = 2
    lev_lower, lev_upper = 1000, 200

    for x in lon:
        for y in lat:    # 使用GC函数定义经纬度
            x_2center = np.abs(x-center_lon)
            y_2center = np.abs(y-center_lat)
            rx = min(x_2center, 360-x_2center) / 360 * (6380*2*np.pi) * np.cos(np.radians(center_lat))    # 使用min函数确保其在地图两端正常
            ry = y_2center / 360 * (6380*2*np.pi)
            r = np.sqrt(rx**2 + (ry*x_y)**2)
            heat.loc[:, y, x] = heat_max * GC(r,d) * v

    save_data = np.zeros((13, 721, 1440), dtype=np.float32)
    save_data = heat.values.astype(np.float32)
    save_path = os.path.join(os.getcwd(), ("heating7000vsin3"))
    os.makedirs(save_path, exist_ok=True)
    np.save(os.path.join(save_path, test_name + '.npy'), save_data)
    return save_data

lat_list = np.arange(-35, 36, 5)
lon_list = np.arange(0, 360, 15)
#lat_list = [0]
#lon_list = [0]
test_id = 0
for center_lat in lat_list:
    for center_lon in lon_list:
        heat = makeheat(center_lat, center_lon, f'{test_id:03}')
        pangu_heating(f'{test_id:03}', heat)
        test_id = test_id + 1
