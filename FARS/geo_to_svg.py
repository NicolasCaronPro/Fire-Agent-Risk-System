import pandas as pd
import re
import math
try:
    import geopandas as gpd
    from shapely.geometry import Polygon, MultiPolygon, MultiPoint, Point
    from shapely.ops import unary_union
except ImportError:
    print("Error: geopandas and shapely are required. Please install them with 'pip install geopandas shapely'")
    exit(1)

def gdf_to_svg_paths(gdf, width=600, height=380, padding=20):
    """
    Converts GeoDataFrame geometries to SVG path strings normalized to a viewBox.
    Includes centroid calculation for labels and aspect ratio correction.
    
    Args:
        gdf: GeoDataFrame containing geometries (expects WGS84: Long/Lat).
        width: Target SVG width.
        height: Target SVG height.
        padding: Padding around the map.
        
    Returns:
        A list of dictionaries with {id: zone_id, path: svg_path_string, cx: label_x, cy: label_y}
    """
    # 1. Get total bounds
    minx, miny, maxx, maxy = gdf.total_bounds
    
    # 2. Aspect Ratio Correction (Mercator-ish)
    # Longitude degrees are shorter than Latitude degrees depending on Latitude.
    avg_lat = (miny + maxy) / 2
    aspect_ratio_correction = math.cos(math.radians(avg_lat))
    
    # 3. Calculate scaling factors on projected bounds
    data_width = (maxx - minx) * aspect_ratio_correction
    data_height = maxy - miny
    
    # Target area dimensions
    target_w = width - 2 * padding
    target_h = height - 2 * padding
    
    # Scale while preserving aspect ratio
    scale = min(target_w / data_width, target_h / data_height)
    
    # Offsets to center the map
    off_x = padding + (target_w - data_width * scale) / 2
    off_y = padding + (target_h - data_height * scale) / 2
    
    paths = []
    
    for idx, row in gdf.iterrows():
        geom = row.geometry
        
        # Try to extract zone_id from various properties, prioritising 'VAL'
        zone_id = None
        for prop in ['VAL', 'num_zone', 'LIB', 'SECT_MET_1', 'SECT_METEO']:
            val = row.get(prop)
            if val is not None:
                # If it's a string like "61 - ...", extract the number
                match = re.search(r'^(\d+)', str(val))
                if match:
                    zone_id = match.group(1)
                    break
        
        if zone_id is None:
            zone_id = str(idx)
        
        if isinstance(geom, Polygon):
            polygons = [geom]
            label_point = geom.representative_point()
        elif isinstance(geom, MultiPolygon):
            polygons = geom.geoms
            label_point = geom.representative_point()
        elif isinstance(geom, (MultiPoint, Point)):
            # MultiPoint / Point: compute convex hull to get a drawable polygon
            hull = geom.convex_hull
            if isinstance(hull, Polygon):
                polygons = [hull]
                label_point = hull.representative_point()
            elif isinstance(hull, MultiPolygon):
                polygons = hull.geoms
                label_point = hull.representative_point()
            else:
                # Degenerate (line or point hull) — skip
                continue
        else:
            continue
            
        svg_parts = []
        for poly in polygons:
            # External ring
            coords = list(poly.exterior.coords)
            path_str = ""
            for i, (x, y) in enumerate(coords):
                # Project X and normalize
                svg_x = ((x - minx) * aspect_ratio_correction) * scale + off_x
                # Flip Y (SVG 0 is top)
                svg_y = height - ((y - miny) * scale + off_y)
                
                cmd = "M" if i == 0 else "L"
                path_str += f"{cmd}{svg_x:.1f} {svg_y:.1f} "
            path_str += "Z"
            svg_parts.append(path_str)
            
            # Internal rings (holes)
            for interior in poly.interiors:
                coords = list(interior.coords)
                path_str = ""
                for i, (x, y) in enumerate(coords):
                    svg_x = ((x - minx) * aspect_ratio_correction) * scale + off_x
                    svg_y = height - ((y - miny) * scale + off_y)
                    cmd = "M" if i == 0 else "L"
                    path_str += f"{cmd}{svg_x:.1f} {svg_y:.1f} "
                path_str += "Z"
                svg_parts.append(path_str)
        
        # Calculate label position
        lx = ((label_point.x - minx) * aspect_ratio_correction) * scale + off_x
        ly = height - ((label_point.y - miny) * scale + off_y)

        paths.append({
            'id': zone_id,
            'label': row.get('LIB', row.get('zoneLabel', f"Zone {zone_id}")),
            'path': " ".join(svg_parts),
            'cx': round(lx, 1),
            'cy': round(ly, 1)
        })
        
    return paths
