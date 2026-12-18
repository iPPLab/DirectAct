"""Small local SVG rasterizer using the system librsvg/cairo libraries."""
import ctypes as C
import ctypes.util
import xml.etree.ElementTree as ET


def rasterize(svg, output, width, height, scale=1):
    r = C.CDLL(ctypes.util.find_library('rsvg-2'))
    c = C.CDLL(ctypes.util.find_library('cairo'))
    g = C.CDLL(ctypes.util.find_library('gobject-2.0'))
    r.rsvg_handle_new_from_data.argtypes = [C.c_char_p, C.c_size_t, C.c_void_p]
    r.rsvg_handle_new_from_data.restype = C.c_void_p
    r.rsvg_handle_render_cairo.argtypes = [C.c_void_p, C.c_void_p]
    r.rsvg_handle_render_cairo.restype = C.c_int
    c.cairo_image_surface_create.argtypes = [C.c_int, C.c_int, C.c_int]
    c.cairo_image_surface_create.restype = C.c_void_p
    c.cairo_create.argtypes = [C.c_void_p]
    c.cairo_create.restype = C.c_void_p
    c.cairo_scale.argtypes = [C.c_void_p, C.c_double, C.c_double]
    c.cairo_surface_write_to_png.argtypes = [C.c_void_p, C.c_char_p]
    c.cairo_destroy.argtypes = [C.c_void_p]
    c.cairo_surface_destroy.argtypes = [C.c_void_p]
    g.g_object_unref.argtypes = [C.c_void_p]
    raw = svg if isinstance(svg, bytes) else svg.encode()
    handle = r.rsvg_handle_new_from_data(raw, len(raw), None)
    if not handle:
        raise ValueError('Invalid SVG')
    surface = c.cairo_image_surface_create(0, round(width*scale), round(height*scale))
    context = c.cairo_create(surface)
    try:
        c.cairo_scale(context, scale, scale)
        if not r.rsvg_handle_render_cairo(handle, context):
            raise RuntimeError('SVG render failed')
        if c.cairo_surface_write_to_png(surface, str(output).encode()) != 0:
            raise RuntimeError('PNG write failed')
    finally:
        c.cairo_destroy(context)
        c.cairo_surface_destroy(surface)
        g.g_object_unref(handle)


NS = 'http://www.w3.org/2000/svg'
ET.register_namespace('', NS)


def element(parent, tag, **attrs):
    return ET.SubElement(parent, '{'+NS+'}'+tag,
                         {k.replace('_', '-'): str(v) for k, v in attrs.items()})


def text(parent, x, y, value, size=20, color='#172333', weight='normal', anchor='start', **attrs):
    node = element(parent, 'text', x=x, y=y, font_size=size, fill=color,
                   font_weight=weight, text_anchor=anchor, **attrs)
    node.text = value
    return node
