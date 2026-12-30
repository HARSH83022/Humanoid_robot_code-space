import xml.etree.ElementTree as ET

tree = ET.parse("D:\\Prompt_class\\robo17\\agum.xml")
root = tree.getroot()

urdf = ET.Element("robot", name="agum_robot")

# ---------- LINK ----------
def create_link(name):
    link = ET.SubElement(urdf, "link", name=name)

    # inertial
    inertial = ET.SubElement(link, "inertial")
    ET.SubElement(inertial, "mass", value="0.2")
    ET.SubElement(inertial, "inertia",
                  ixx="0.01", iyy="0.01", izz="0.01",
                  ixy="0", ixz="0", iyz="0")

    # visual
    visual = ET.SubElement(link, "visual")
    geometry = ET.SubElement(visual, "geometry")
    ET.SubElement(geometry, "box", size="0.05 0.05 0.1")

    # collision
    collision = ET.SubElement(link, "collision")
    geometry_c = ET.SubElement(collision, "geometry")
    ET.SubElement(geometry_c, "box", size="0.05 0.05 0.1")

    return link


# ---------- JOINT ----------
def create_joint(name, parent, child, axis="0 1 0"):
    joint = ET.SubElement(urdf, "joint", name=name, type="revolute")

    ET.SubElement(joint, "parent", link=parent)
    ET.SubElement(joint, "child", link=child)

    ET.SubElement(joint, "origin", xyz="0 0 0", rpy="0 0 0")
    ET.SubElement(joint, "axis", xyz=axis)

    ET.SubElement(joint, "limit",
                  lower="-1.57",
                  upper="1.57",
                  effort="10",
                  velocity="5")

    return joint


# ---------- PARSE ----------
def parse_body(body, parent_name=None):

    name = body.get("name", "unnamed")

    create_link(name)

    if parent_name:
        create_joint(name+"_joint", parent_name, name)

    for child in body.findall("body"):
        parse_body(child, name)


# ---------- ROOT ----------
worldbody = root.find("worldbody")

root_body = worldbody.find("body")
root_name = root_body.get("name")

create_link(root_name)

# floating base
joint = ET.SubElement(urdf, "joint", name="root_joint", type="floating")
ET.SubElement(joint, "parent", link="world")
ET.SubElement(joint, "child", link=root_name)

# बाकी bodies
for child in root_body.findall("body"):
    parse_body(child, root_name)


# ---------- SAVE ----------
tree = ET.ElementTree(urdf)
tree.write("agum.urdf")

print("✅ PROPER URDF generated!")