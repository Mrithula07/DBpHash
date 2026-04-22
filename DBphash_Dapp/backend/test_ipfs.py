from ipfs_utils import upload_to_ipfs

cid = upload_to_ipfs("E:/Edrive_mrithu_laptop/CLG/Sem 8/DMphash_System/data/raw/image058.bmp")  # Put any image in backend folder
print("CID:", cid)
print("Gateway URL: http://127.0.0.1:8080/ipfs/" + cid)
