#!/usr/bin/env python3

'''
# Team ID:          #2225
# Theme:            Krishi Drone (KD)
# Author List:      Rudain Shiyas, Anna John Daniel, Vinayak S, Razin Moyi A N K
# Filename:         task1a.py
# Functions:        get_sorted_marker_corners, find_infected_plant, main
# Global variables: None
'''

import cv2
import numpy as np
import argparse
import operator


def get_sorted_marker_corners(marker_map):
    marker_centers = {}
    for marker_id, corner in marker_map.items():
        center = np.mean(corner, axis=0)
        marker_centers[marker_id] = center
    
    sorted_by_y = sorted(marker_centers.items(), key=lambda x: x[1][1])
    top_two = sorted(sorted_by_y[:2], key=lambda x: x[1][0])
    bottom_two = sorted(sorted_by_y[2:], key=lambda x: x[1][0])
    
    top_left_id = top_two[0][0]
    top_right_id = top_two[1][0]
    bottom_left_id = bottom_two[0][0]
    bottom_right_id = bottom_two[1][0]
    
    return (
        marker_map[top_left_id][0],
        marker_map[top_right_id][1],
        marker_map[bottom_right_id][2],
        marker_map[bottom_left_id][3],
        [top_left_id, top_right_id, bottom_right_id, bottom_left_id]
    )

def find_infected_plant(block_image, block_num):
    hsv_image = cv2.cvtColor(block_image, cv2.COLOR_BGR2HSV)
    debug_img = block_image.copy()

    lower_green = np.array([30, 40, 40])
    upper_green = np.array([90, 255, 255])
    green_mask = cv2.inRange(hsv_image, lower_green, upper_green)
    
    lower_yellow_for_contour = np.array([15, 80, 80])
    upper_yellow_for_contour = np.array([35, 255, 255])
    yellow_mask = cv2.inRange(hsv_image, lower_yellow_for_contour, upper_yellow_for_contour)
    
    mask_for_contours = cv2.bitwise_or(green_mask, yellow_mask)
    
    lower_infected = np.array([15, 80, 80])
    upper_infected = np.array([40, 255, 255])
    
    infected_mask = cv2.inRange(hsv_image, lower_infected, upper_infected)

    kernel_size = 11  # changed from 7 for more precise detecting :Razin
    kernel = np.ones((kernel_size, kernel_size), np.uint8) 
    
    cleaned_mask = cv2.morphologyEx(mask_for_contours, cv2.MORPH_OPEN, kernel, iterations=1)

    contours, _ = cv2.findContours(cleaned_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    
    print(f"\n=== BLOCK {block_num} DEBUG ===")
    print(f"Total contours found (before filter): {len(contours)}")

    min_area = 0 #temperarily turned off: else error :Razin
    contours = [cnt for cnt in contours if cv2.contourArea(cnt) > min_area]
    print(f"After area filtering (>{min_area}): {len(contours)}")
    
    if len(contours) > 6:
        contours = sorted(contours, key=cv2.contourArea, reverse=True)[:6]
        print(f"After taking top 6: {len(contours)}")
    
    if len(contours) < 6:
        print(f"ERROR: Only {len(contours)} contours found, need 6")
        return f"P{block_num}E" # default value :Razin
    
    centroids = []
    
    min_plant_area = 0 #temperarily turned off: else error :Razin
    
    for i, cnt in enumerate(contours):
        M = cv2.moments(cnt)
        if M["m00"] != 0 and cv2.contourArea(cnt) > min_plant_area:
            cx = int(M["m10"] / M["m00"])
            cy = int(M["m01"] / M["m00"])
            centroids.append(((cx, cy), cnt))
            area = cv2.contourArea(cnt)
            print(f"  Contour {i}: centroid=({cx}, {cy}), area={area:.0f}")

    print(f"Total contours used (after area filter): {len(centroids)}")

    block_mid_x = block_image.shape[1] / 2
    print(f"Block width: {block_image.shape[1]}, mid_x: {block_mid_x}")
    
    left_column = [c for c in centroids if c[0][0] <= block_mid_x]
    right_column = [c for c in centroids if c[0][0] > block_mid_x]
    
    print(f"Left column: {len(left_column)} plants, Right column: {len(right_column)} plants")

    if len(left_column) > 3: # remove noise :Razin
         left_column.sort(key=lambda p: cv2.contourArea(p[1]), reverse=True)
         left_column = left_column[:3]
         print(f"WARN: Filtered Left column down to 3 largest.")
    if len(right_column) > 3:
         right_column.sort(key=lambda p: cv2.contourArea(p[1]), reverse=True)
         right_column = right_column[:3]
         print(f"WARN: Filtered Right column down to 3 largest.")
         
    left_column.sort(key=lambda p: p[0][1])
    right_column.sort(key=lambda p: p[0][1])

    sorted_centroids = left_column + right_column
    
    
    if len(sorted_centroids) != 6:
        print(f"ERROR: After sorting, got {len(sorted_centroids)} plants instead of 6")
        return f"P{block_num}E" # default value :Razin
    
    plant_ids_ordered = ['A', 'B', 'C', 'D', 'E', 'F']
    sorted_plants = {}
    
    for i, data in enumerate(sorted_centroids):
        if i < 6:
            plant_id = plant_ids_ordered[i]
            sorted_plants[plant_id] = data[1]
    
    infection_counts = {}
    print("\nInfection Analysis:")
    for plant_id in plant_ids_ordered:
        if plant_id in sorted_plants:
            contour = sorted_plants[plant_id]
            
            M = cv2.moments(contour)
            cx = int(M["m10"] / M["m00"])
            cy = int(M["m01"] / M["m00"])
            
            temp_mask = np.zeros_like(infected_mask)
            cv2.drawContours(temp_mask, [contour], -1, 255, thickness=cv2.FILLED) 
            infection_in_plant = cv2.bitwise_and(infected_mask, temp_mask)
            infection_counts[plant_id] = cv2.countNonZero(infection_in_plant)
            
            cv2.drawContours(debug_img, [contour], -1, (0, 255, 0), 2)
            cv2.putText(debug_img, f"{plant_id}:{infection_counts[plant_id]}", 
                        (cx-20, cy), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 0, 255), 2)
            
            print(f"  Plant {plant_id}: {infection_counts[plant_id]} infected pixels at ({cx}, {cy})")
        else:
             infection_counts[plant_id] = 0
             print(f"  Plant {plant_id}: MISSING (0 infected pixels)")


    cv2.imwrite(f"debug_block{block_num}_labeled.jpg", debug_img)
    cv2.imwrite(f"debug_block{block_num}_mask.jpg", cleaned_mask)
    cv2.imwrite(f"debug_block{block_num}_infected.jpg", infected_mask)
    print(f"Debug images saved: debug_block{block_num}_*.jpg")

    if not any(infection_counts.values()):
        return f"P{block_num}N"

    most_infected_plant_id = max(infection_counts.items(), key=operator.itemgetter(1))[0]
    max_infection = infection_counts[most_infected_plant_id]
    
    print(f"\nMOST INFECTED: Plant {most_infected_plant_id} with {max_infection} pixels")
    print(f"Result: P{block_num}{most_infected_plant_id}")
    
    return f"P{block_num}{most_infected_plant_id}"


def main():
    parser = argparse.ArgumentParser(description='Detect infected plants from an image of a field.')
    parser.add_argument('--image', type=str, required=True, help='Path to the input image file.')
    args = parser.parse_args()
    image_path = args.image

    image = cv2.imread(image_path)
    if image is None:
        print(f"Error: Could not load image at {image_path}")
        return

    aruco_dict = cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_4X4_100)
    aruco_params = cv2.aruco.DetectorParameters_create()
    corners, ids, _ = cv2.aruco.detectMarkers(image, aruco_dict, parameters=aruco_params)

    if ids is None or len(ids) < 4:
        print(f"Error: Could not detect 4 ArUco markers.")
        return
        
    marker_map = {marker_id[0]: corner[0] for marker_id, corner in zip(ids, corners)}
    detected_marker_ids = sorted(marker_map.keys())

    top_left = marker_map[detected_marker_ids[0]][0]
    top_right = marker_map[detected_marker_ids[1]][1]
    bottom_right = marker_map[detected_marker_ids[2]][2]
    bottom_left = marker_map[detected_marker_ids[3]][3]

    print(f"Detected marker IDs (sorted): {detected_marker_ids}")

    src_pts = np.array([top_left, top_right, bottom_right, bottom_left], dtype='float32')

    width, height = 751, 753
    dst_pts = np.array([[0, 0], [width - 1, 0], [width - 1, height - 1], [0, height - 1]], dtype='float32')

    transform_matrix = cv2.getPerspectiveTransform(src_pts, dst_pts)
    warped_image = cv2.warpPerspective(image, transform_matrix, (width, height))
    
    cv2.imwrite("debug_warped.jpg", warped_image)
    print("Warped image saved: debug_warped.jpg")

    block_1_img = warped_image[447:679, 70:303]
    block_2_img = warped_image[447:679, 447:679]
    
    cv2.imwrite("debug_block1.jpg", block_1_img)
    cv2.imwrite("debug_block2.jpg", block_2_img)

    infected_id_block1 = find_infected_plant(block_1_img, 1)
    infected_id_block2 = find_infected_plant(block_2_img, 2)

    output_filename = "results_task1a.txt" 
    output_content = (
        f"Detected marker IDs: {detected_marker_ids}\n\n"
        f"Infected plant in Block 1: {infected_id_block1}\n"
        f"Infected plant in Block 2: {infected_id_block2}\n"
    )

    with open(output_filename, "w") as f:
        f.write(output_content)
    
    print("\n" + "="*50)
    print("FINAL OUTPUT:")
    print("="*50)
    print(output_content)


if __name__ == "__main__":
    main()
