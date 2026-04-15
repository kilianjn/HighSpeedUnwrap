# -*- coding: utf-8 -*-
"""
Created on Thu Feb 19 10:36:58 2017

Functions to read and write xml/recs.
The information in the xml header will be converted into a nested dictionary,
e.g. like this:

 general_info['Examination Date'] =

{'Level': 'Examination',
 'Name': 'Examination Date',
 'Tag': '0x00400244',
 'Type': 'Date',
 'Value': '2017.02.01'}

All dictionary entrys are automatically derived from the xml file. 

@authors: Peter Koken, PFL-H, and Christian Stehning, FC-S04
"""

from pathlib import Path
import struct
import copy
import numpy as np
import xml.etree.ElementTree as ET


# The maximum integer value the data in the rec-file are scaled to.
# Appears to be 1023 for whatever reason. 

max_int_scale_value = 1023

def changeType(instr):
    # for complete enum see system\patientadmin\ext\ildm\imldmrcd.h
    if (instr == '1'):
        return 'R'
    elif (instr == '2'):
        return 'I'
    elif (instr == '3'):
        return 'P'
    else:
        return 'M'

def changeSeq(instr):
      # for complete enum see system\patientadmin\ext\ildm\imldmrcd.h
    if (instr == '0'):
        return 'IR'
    elif (instr == '1'):
        return 'SE'
    else:
        return 'FFE'

def changeContrast(instr):
    # for complete enum see system\recon\ext\istaticcontrol\argrcrcd.h
    if (instr == '0'):
        return 'DIFFUSION'
    elif (instr == '1'):
        return 'FLOW_ENCODED'
    elif (instr == '2'):
        return 'FLUID_ATTENUATED'
    elif (instr == '3'):
        return 'PERFUSION'
    elif (instr == '4'):
        return 'PROTON_DENSITY'
    elif (instr == '5'):
        return 'STIR'
    elif (instr == '6'):
        return 'TAGGING'
    elif (instr == '7'):
        return 'T1'
    elif (instr == '8'):
        return 'T2'
    elif (instr == '9'):
        return 'T2_STAR'
    elif (instr == '10'):
        return 'TOF'
    else:
        return 'UNKOWN'

def convertType(instr):
    if (instr == "Int32") or (instr == "Int16") or (instr == "UInt16"):
        return int
    elif (instr == "Float") or (instr == "Double"):
        return float
    elif (instr == "Boolean"):
        return bool
    else:
        return str


def convertBool(instr):
    if (instr == "N"):
        return False
    else:
        return True


def convertXMLAttribute(child):
    typ = convertType(child.attrib['Type'])
    if 'ArraySize' in child.attrib:
        value = np.fromstring(child.text, typ, sep=' ')
        value.shape = int(child.attrib['ArraySize'])
    else:
        if (typ == bool):
            value = convertBool(child.text)
        else:
            value = typ(child.text)
    return {child.attrib['Name']:value}
    
def convertXMLValue(child):
    typ = convertType(child.attrib['Type'])
    if 'ArraySize' in child.attrib:
        value = np.fromstring(child.text, typ, sep=' ')
        value.shape = int(child.attrib['ArraySize'])
    else:
        if (typ == bool):
            value = convertBool(child.text)
        else:
            value = typ(child.text)
    return {'Value': value}
    
def convertXML2Dict(child):
    typ = convertType(child.attrib['Type'])
    if 'ArraySize' in child.attrib:
        #value = np.zeros(int(child.attrib['ArraySize']))
        value = np.fromstring(child.text, typ, sep=' ')

        #There may be data which formally have array size 2, but only one value. Need to cope with this
        npad = int(child.attrib['ArraySize']) - len(value)
        value = np.pad(value, pad_width=npad, mode='constant', constant_values=0)[npad:]    

        value.shape = int(child.attrib['ArraySize'])
    else:
        if (typ == bool):
            value = convertBool(child.text)
        else:
            value = typ(child.text)
    
    this_dict = child.attrib
    this_dict['Value'] = value    
    return this_dict  
    
    
def formatForPrideXML(item):
    prideXMLStr = ''
    
    #An array
    if isinstance(item, np.ndarray):
        for column in item:
            if isinstance(column,float):
                prideXMLStr += str("%10.4E"% column)
            else: 
                prideXMLStr += str(column)
            prideXMLStr +=' '
    
    # A single float
    elif isinstance(item,float):
        prideXMLStr = str("%10.4E"% item)
        
    # A boolean
    elif isinstance(item, bool):
       prideXMLStr = ('Y' if item else 'N')
        
    # Something else        
    else: 
        prideXMLStr = str(item)
        
    return prideXMLStr    
    
    
def hasImageType(img_defs, imgtype):
    if any(img_def['key_section']['Type']['Value'] == imgtype for img_def in img_defs):
    # if len( list(filter(lambda idef: idef['Type'] == imgtype, img_def)) ) > 0:
        return True
    else:
        return False


def validateFilename(filename, suffix='.xml'):
    assert suffix.lower() in ['.xml', '.rec']
    if Path(filename).suffix.lower() != suffix.lower():
        raise ValueError('File suffix should be "{}", not "{}"'.format(suffix, Path(filename).suffix))

    
def read_xml(filename):
    validateFilename(filename, '.xml')

    general_info = {} # will become a nested dictionary
    series_info = [] # will become a list of nested dictionaries

    tree = ET.parse(filename)
    root = tree.getroot()
    for series in  root.iter('Series_Info'):
        for child in series:
            general_info[child.attrib['Name']] = convertXML2Dict(child)        
            
    for images in root.iter('Image_Array'):        
        # First browse the "key" section
        for image in images:
            # Empty dictionary for this slice
            this_slice = {}
            for child in image:
                key_section = {}
                if 'Name' in child.attrib:
                    this_slice[child.attrib['Name']] = convertXML2Dict(child) 
                else:
                    # This is an attribute in the "key" section
                    for keyattr in child:
                        key_section[keyattr.attrib['Name']] = convertXML2Dict(keyattr)
                    this_slice['key_section'] = key_section
            
            series_info.append(this_slice)
                    
    return general_info, series_info


def write_xml(filename, generalDict, seriesDicts):
    validateFilename(filename, '.xml')

    root = ET.Element("PRIDE_V5")
    series_info = ET.SubElement(root, "Series_Info")
  
    # We need to create local deep copies because we pop out items
    local_general_dict = copy.deepcopy(generalDict)
    local_series_dict = copy.deepcopy(seriesDicts)
    
    # Write out general info
    for key in local_general_dict.keys():
        dict_for_curkey = local_general_dict[key]
        value = dict_for_curkey.pop("Value")
        ET.SubElement(series_info, "Attribute", dict_for_curkey, Name=str(key)).text = formatForPrideXML(value)
                        
    # Write out series infos
    image_array_info = ET.SubElement(root, "Image_Array")
    for imageDict in local_series_dict:
                 
        # Info per slice
        image_info = ET.SubElement(image_array_info, "Image_Info")
        
        # Start with the key section
        key_section = ET.SubElement(image_info, "Key")
        keySectionDict = imageDict.pop("key_section") 
            
        for key in keySectionDict:
            dict_for_curkey = keySectionDict[key]
            value = dict_for_curkey.pop("Value")
            ET.SubElement(key_section, "Attribute", dict_for_curkey, Name=str(key)).text = formatForPrideXML(value)
            
        # Now do the remaining lines
        for key in imageDict.keys():
            dict_for_curkey = imageDict[key] 
            value = dict_for_curkey.pop("Value")
            ET.SubElement(image_info, "Attribute", dict_for_curkey, Name=str(key)).text = formatForPrideXML(value)
                               
    tree = ET.ElementTree(root)
    ET.indent(tree, space='    ')
    tree.write(filename, encoding='utf-8')
    
    del local_general_dict
    del local_series_dict


def read_rec(filename, series_info, dv):
    validateFilename(filename, '.REC')
    
    with open(filename,mode="rb") as fid:
        images = []
        for img in series_info:
            bytes_per_pixel = (img['Pixel Size']['Value'] - 1) // 8 + 1
            size = [img['Resolution X']['Value'], img['Resolution Y']['Value']]
            data = fid.read(bytes_per_pixel*np.prod(size))
            # reformat to unsigned short
            format_string = '@'+str(np.prod(size))+'H'
            data = np.reshape(np.array(struct.unpack_from(format_string,data),dtype='float32'),size)
            # rescale to float
            ri = img['Rescale Intercept']['Value']
            rs = img['Rescale Slope']['Value']
            ss = img['Scale Slope']['Value']
            if dv:
                data = (data * rs) + ri
            else:
                data = (1.0/ss)*data + ri/(rs*ss)
            images.append(data)
    return images    


def write_rec(filename, data, series_info, venc=0):
    validateFilename(filename, '.REC')

    with open(filename,mode="wb") as fid:
        for img in series_info:
            islice = img['key_section']['Slice']['Value']
            echo = img['key_section']['Echo']['Value']
            dyn = img['key_section']['Dynamic']['Value']
            phase = img['key_section']['Phase']['Value']
            diff_b = img['key_section']['BValue']['Value']
            diff_ori = img['key_section']['Grad Orient']['Value']
            
            frame = data[:,:,islice-1,echo-1,diff_ori-1,diff_b-1,phase-1,dyn-1]
            if (img['key_section']['Type']['Value'] == 'R'):
                frame = np.real(frame)
            elif (img['key_section']['Type']['Value'] == 'I'):
                frame = np.imag(frame)
            elif (img['key_section']['Type']['Value'] == 'M'):
                frame = np.abs(frame)
            elif (img['key_section']['Type']['Value'] == 'P'):
                scale = 1.0
                if img['Contrast Type']['Value'] == 'FLOW_ENCODED' and venc > 0:
                    scale = np.pi/venc
                frame = np.angle(frame) / scale
            maximum = np.max(frame)
            minimum = np.min(frame)

            # Convert to unsigned short
            ushort_data = np.short(max_int_scale_value * (frame - minimum) / (maximum-minimum) )
            
            # Adjust scale slope and intercept
            ss = float(max_int_scale_value) / (maximum - minimum)
            rs = 1.0
            ri = ss * rs * minimum  

            img['Scale Slope']['Value'] = ss
            img['Rescale Slope']['Value'] = rs
            img['Rescale Intercept']['Value'] = ri
 
            fid.write(ushort_data)

        fid.close()


def to_nd_array(images, general_info, series_info):
    n_slices = general_info['Max No Slices']['Value']
    nx = series_info[0]['Resolution X']['Value']
    ny = series_info[0]['Resolution Y']['Value']
    n_echoes = general_info['Max No Echoes']['Value']
    n_diff_ori = general_info['Max No Gradient Orients']['Value']
    n_diff_b = general_info['Max No B Values']['Value']
    n_phases = general_info['Max No Phases']['Value']
    n_dyn = general_info['Max No Dynamics']['Value']

    nd_array = np.zeros((nx,ny,n_slices,n_echoes,n_diff_ori, n_diff_b,n_phases,n_dyn),dtype=complex)

    hasReal = hasImageType(series_info,'R')
    hasImag = hasImageType( series_info,'I')
    hasMagn = hasImageType(series_info,'M')
    hasPhase = hasImageType(series_info,'P')

    for index,img in enumerate(series_info):
        islice = img['key_section']['Slice']['Value']
        echo = img['key_section']['Echo']['Value']
        dyn = img['key_section']['Dynamic']['Value']
        phase = img['key_section']['Phase']['Value']
        diff_b = img['key_section']['BValue']['Value']
        diff_ori = img['key_section']['Grad Orient']['Value']
    
        if (img['Resolution X']['Value'] == nx) and (img['Resolution Y']['Value'] == ny):
            if hasReal and hasImag:
                if (img['key_section']['Type']['Value'] == 'R'):
                    nd_array.real[:,:,islice-1,echo-1,diff_ori-1,diff_b-1,phase-1,dyn-1] = images[index]
                elif (img['key_section']['Type']['Value'] == 'I'):
                    nd_array.imag[:,:,islice-1,echo-1,diff_ori-1,diff_b-1,phase-1,dyn-1] = images[index]
            elif hasMagn:
                if (img['key_section']['Type']['Value'] == 'M'):
                    nd_array[:,:,islice-1,echo-1,diff_ori-1,diff_b-1,phase-1,dyn-1] = images[index]

    # When only M and P, apply phase in second pass to get complex data
    if hasMagn and hasPhase and (not hasReal or not hasImag):
        for index,img in enumerate(series_info):
            islice = img['key_section']['Slice']['Value']
            echo = img['key_section']['Echo']['Value']
            dyn = img['key_section']['Dynamic']['Value']
            phase = img['key_section']['Phase']['Value']
            diff_b = img['key_section']['BValue']['Value']
            diff_ori = img['key_section']['Grad Orient']['Value']

            if (img['Resolution X']['Value'] == nx) and (img['Resolution Y']['Value'] == ny):
                if (img['key_section']['Type']['Value'] == 'P'):
                    scale = 1.0
                    if img['Contrast Type']['Value'] == 'FLOW_ENCODED':
                        venc = np.linalg.norm(general_info['Phase Encoding Velocity']['Value'])
                        if venc > 0:
                            scale = np.pi/venc
                    nd_array[:,:,islice-1,echo-1,diff_ori-1,diff_b-1,phase-1,dyn-1] *= np.exp(1j*images[index]*scale)
    return nd_array


def read_xmlrec(filename, dv=False):
    """Read an xml/rec file pair. All xml entries will be
    converted into nested dictionaries.
    """
    filename = Path(filename)

    if filename.with_suffix('.xml').exists():
        general_info, series_info = read_xml(filename.with_suffix('.xml'))
    else:
        raise IOError('{} not found!'.format(filename.with_suffix('.xml')))
    
    if filename.with_suffix('.REC').exists():
        images = read_rec(filename.with_suffix('.REC'), series_info, dv)
    else:
        raise IOError('{} not found!'.format(filename.with_suffix('.REC')))

    return [images, general_info, series_info ]    


def write_xmlrec(filename, general_info, series_info, data):
    """Writes the data set to file. Please note that the dictionary
    entries for the rescale slope and intercept are modified by
    this routing according to the min/max values in your data.
    """
    filename = Path(filename)

    # venc needed for special case rescaling of flow encoded data
    venc = np.linalg.norm(general_info['Phase Encoding Velocity']['Value'])
    # Write rec first, because it modifies the scaling in the dictionary
    write_rec(filename.with_suffix('.REC'), data, series_info, venc)
    # Write out the xml header
    write_xml(filename.with_suffix('.xml'), general_info, series_info)


def level_window_all_images(images, image_defs, general_info):
    """Apply the level and window values to given dataset.

    XMLREC must have been read from disc with the `dv` (data value)
    flag set to `True`.
    """
    scaled_images = []
    for img, img_def in zip(images, image_defs):
        center = img_def['Window Center']
        width = img_def['Window Width']
        lvl_wndw_array = np.zeros_like(img)
        min_value = 0
        max_value = np.amax(img)
        lower_window = center - width / 2.0
        upper_window = center + width / 2.0

        lvl_wndw_array = (max_value / width) * (img - lower_window)
        lvl_wndw_array[img < lower_window] = min_value
        lvl_wndw_array[img > upper_window] = max_value

        maximum = np.amax(lvl_wndw_array)
        minimum = np.amin(lvl_wndw_array)

        lvl_wndw_array = (lvl_wndw_array - minimum) * (255.0 / (maximum - minimum))

        scaled_images.append(lvl_wndw_array)
    return scaled_images