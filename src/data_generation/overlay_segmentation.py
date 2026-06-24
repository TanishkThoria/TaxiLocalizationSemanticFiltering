from PIL import Image
import numpy as np

def overlay_mask(rgb_path, mask_hold_short, mask_twy_center, mask_other_lines, mask_rwy_pavement, mask_bkgrd, output_path, alpha=90):
    # overlay colors
    color_hold_short = (255,0,0)
    color_twy_center = (180,180,0)
    color_other_lines = (0,180,180)
    color_rwy_pavement = (0,0,255)
    color_bkgrd = (0,255,0)
    
    # ppen image and convert masks to Image objects
    image = Image.open(rgb_path).convert("RGB")
    mask_hold_short = Image.fromarray((mask_hold_short * 255).astype(np.uint8)).convert("L")
    mask_twy_center = Image.fromarray((mask_twy_center * 255).astype(np.uint8)).convert("L")
    mask_other_lines = Image.fromarray((mask_other_lines * 255).astype(np.uint8)).convert("L")
    mask_rwy_pavement = Image.fromarray((mask_rwy_pavement * 255).astype(np.uint8)).convert("L")
    mask_bkgrd = Image.fromarray((mask_bkgrd * 255).astype(np.uint8)).convert("L")
    
    # Create an overlay in the chosen color with the same size as the image
    overlay_hold_short = Image.new("RGBA", image.size, color_hold_short + (0,))
    overlay_twy_center = Image.new("RGBA", image.size, color_twy_center + (0,))
    overlay_other_lines = Image.new("RGBA", image.size, color_other_lines + (0,))
    overlay_rwy_pavement = Image.new("RGBA", image.size, color_rwy_pavement + (0,))
    overlay_bkgrd = Image.new("RGBA", image.size, color_bkgrd + (0,))
    
    # Apply the mask to the overlay with the specified transparency
    overlay_hold_short.putalpha(mask_hold_short.point(lambda p: alpha if p > 0 else 0))
    overlay_twy_center.putalpha(mask_twy_center.point(lambda p: alpha if p > 0 else 0))
    overlay_other_lines.putalpha(mask_other_lines.point(lambda p: alpha if p > 0 else 0))
    overlay_rwy_pavement.putalpha(mask_rwy_pavement.point(lambda p: alpha if p > 0 else 0))
    overlay_bkgrd.putalpha(mask_bkgrd.point(lambda p: alpha if p > 0 else 0))

    # Composite the overlay onto the original image
    result = Image.alpha_composite(image.convert("RGBA"), overlay_hold_short)
    result = Image.alpha_composite(result,overlay_twy_center)
    result = Image.alpha_composite(result,overlay_other_lines)
    result = Image.alpha_composite(result,overlay_rwy_pavement)
    result = Image.alpha_composite(result,overlay_bkgrd)
    
    # Save the output image
    result.convert("RGB").save(output_path)
    
# Example usage
# overlay_mask("test_xp.png", "test_pavement.png", "test_runways.png", "test_taxi.png","test_hold.png","test_masked.png")
