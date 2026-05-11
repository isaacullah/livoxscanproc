import ezdxf
import csv
import sys

# Configure files here
dxf_file = "Plan 2026-03-03 102046_export_3D.dxf" # Replace with DXF file name
csv_file = "disto_coordinates.csv" # Replace with output csv name
method = 'points' # 'points' to extract disto points, 'lines' to extract disto lines

############################################################

def extract_disto_points(dxf_path, csv_path):
    '''
    Converts a leica disto dxf points file to a comma delineated csv file.
    This method extracts the actual point from the crosshairs recorded by
    the disto.
    '''
    try:
        doc = ezdxf.readfile(dxf_path)
        msp = doc.modelspace()
        
        seen_points = []
        # Tolerance for identifying "identical" points (e.g., 1 millimeter)
        tolerance = 0.001 

        with open(csv_path, mode='w', newline='') as csv_file:
            writer = csv.writer(csv_file)
            writer.writerow(['Shot #', 'X', 'Y', 'Z', 'Layer'])
            
            shot_count = 0
            for entity in msp.query('LINE'):
                # Calculate the midpoint
                mid_x = (entity.dxf.start.x + entity.dxf.end.x) / 2
                mid_y = (entity.dxf.start.y + entity.dxf.end.y) / 2
                mid_z = (entity.dxf.start.z + entity.dxf.end.z) / 2
                
                current_point = (mid_x, mid_y, mid_z)
                
                # Check if we've already recorded this point (within tolerance)
                is_duplicate = False
                for prev_p in seen_points:
                    if all(abs(current_point[i] - prev_p[i]) < tolerance for i in range(3)):
                        is_duplicate = True
                        break
                
                if not is_duplicate:
                    shot_count += 1
                    seen_points.append(current_point)
                    writer.writerow([shot_count, mid_x, mid_y, mid_z, entity.dxf.layer])
                
        print(f"Success! Filtered duplicates. Extracted {shot_count} unique shots.")

    except Exception as e:
        print(f"Error: {e}")

def extract_disto_lines(dxf_path, csv_path):
    '''
    Converts a dxf file to a comma delineated csv file.
    For disto points, these will consist of the end points of crosshair
    lines centered on the actual point.
    For disto lines, these will be the coordinates of the end points and
    nodes.
    '''
    try:
        doc = ezdxf.readfile(dxf_file) # Load the DXF file
    except IOError:
        print(f"Not a DXF file or a generic I/O error: {dxf_file}")
        sys.exit(1)
    except ezdxf.DXFStructureError:
        print(f"Invalid or corrupted DXF file: {dxf_file}")
        sys.exit(2)

    msp = doc.modelspace()
    
    # Data to be written to the CSV file
    data = []
    # CSV header
    header = ['Entity Type', 'Layer', 'X Coordinate', 'Y Coordinate', 'Z Coordinate']

    # Iterate over all entities in model space
    for entity in msp.query('*'):
        entity_type = entity.dxftype()
        layer = entity.dxf.layer

        if entity_type == 'LINE':
            start_point = entity.dxf.start
            end_point = entity.dxf.end
            data.append([entity_type, layer, start_point.x, start_point.y, start_point.z])
            data.append([entity_type, layer, end_point.x, end_point.y, end_point.z])
        
        elif entity_type == 'LWPOLYLINE':
            # LWPOLYLINE stores points as a sequence of (x, y, [z], [bulge]) tuples
            for point in entity.get_points():
                # Points are returned as Vec3 objects
                data.append([entity_type, layer, point[0], point[1], point[2] if len(point) > 2 else 0])

        elif entity_type == 'POINT':
            point = entity.dxf.location
            data.append([entity_type, layer, point.x, point.y, point.z])
        
        # Add logic for other entity types (e.g., CIRCLE, ARC, TEXT) as needed

    # Write the data to a CSV file
    with open(csv_file, mode='w', newline='', encoding='utf8') as file:
        writer = csv.writer(file)
        writer.writerow(header)
        writer.writerows(data)
    
    print(f"Successfully converted '{dxf_file}' to '{csv_file}'")

##############################################################
# Usage
if method == 'points':
    extract_disto_points(dxf_file, csv_file)
elif method == 'lines':
    extract_disto_lines(dxf_file, csv_file)
else:
    print('Wrong method specified. Please choose points or lines.')
