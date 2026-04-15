#!/usr/bin/env python3

from asrecon import xmlrec
from pathlib import Path
import numpy as np
from asrecon import unwrap


orientations = {'Coronal': {'x': 'RL', 'y': 'FH', 'z': 'AP'},
                'Sagittal': {'x': 'AP', 'y': 'FH', 'z': 'RL'},
                'Transversal': {'x': 'RL', 'y': 'AP', 'z': 'FH'}}
                
inPath = Path.home() / 'Desktop\\Coding\\HighSpeedUnwrap\\qflow_example'
outPath = Path.home() / 'Desktop\\Coding\\HighSpeedUnwrap\\qflow_example\\results'

for series in ['060a_32']:
    inFile = inPath / '{}.xml'.format(series)
    images, general_info, series_info = xmlrec.read_xmlrec(inFile)

    assert(series_info[0]['Contrast Type']['Value'] == 'FLOW_ENCODED')
    arr = xmlrec.to_nd_array(images, general_info, series_info)
    orientation = orientations[series_info[0]['Slice Orientation']['Value']]
    d = [1.] * 4 # stepsizes in mm or msec
    for i, dir in enumerate(['y', 'x', 'z']):
        d[i] = general_info['FOV {}'.format(orientation[dir])]['Value'] / arr.shape[i]
    phasecoords = list(set([s['Trigger Time']['Value'] for s in series_info]))
    phasecoords.sort()
    d[3] = np.mean([phasecoords[i+1] - phasecoords[i] for i in range(len(phasecoords)-1)])

    method = 'ROMEO' # 'Laplace', 'iterativeGraphCuts', 'ROMEO'
    
    (ny, nx, nz, _, _, _, nt, _) = arr.shape
    arr4D = arr[:, :, :, 0, 0, 0, :, 0].reshape((ny, nx, nz, nt))
    unwrapped, vencFactor = unwrap.unwrap(arr4D, d[0], d[1], d[2], d[3], method=method, dataCost=False)
    arr[:, :, :, 0, 0, 0, :, 0] = unwrapped

    general_info['Phase Encoding Velocity']['Value'] *= vencFactor

    outFile = Path(outPath / '{}_{}_noDataCostNoDrift.xml'.format(inFile.stem, method))
    xmlrec.write_xmlrec(outFile, general_info, series_info, arr)