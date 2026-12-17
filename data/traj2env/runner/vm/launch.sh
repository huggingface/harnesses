#!/bin/bash
# Dedicated disposable QEMU guest. No host privileges, no outbound networking.
set -euo pipefail
umask 077
unset HF_TOKEN HUGGING_FACE_HUB_TOKEN
cd "$(dirname "$0")"/tmp
pool=0
cores=3
case "${1:-first}" in
 prepare|first) ;;
 solver[0-9][0-9]|control[0-9][0-9])
    # prepare runs depmod once. Only immutable packages are shared.
    test -f .pool-prepared
    pool=1
    cores=${ATLAS_VM_VCPUS:-2}
    [[ "$cores" =~ ^[23]$ ]] || exit 2
    mkdir "$1"
    for d in guest host dockertmp; do ln -s "../$d" "$1/$d"; done
    cd "$1";;
 second|third|fourth)
    mkdir -p "$1/scratch"
    for d in guest host dockertmp; do
      test -d "$1/$d" || cp -al "$d" "$1/"
    done
    cd "$1";;
 *) exit 2;;
esac
if [ -f vm.pid ] && kill -0 "$(cat vm.pid)" 2>/dev/null;then echo "VM already running";exit 1;fi
export LD_LIBRARY_PATH="$PWD/host/usr/lib/x86_64-linux-gnu:$PWD/host/lib/x86_64-linux-gnu"
export QEMU_MODULE_DIR="$PWD/host/usr/lib/x86_64-linux-gnu/qemu"
ver=$(basename guest/lib/modules/*)
if (( ! pool )); then
  ln -sf ../bin/kmod host/sbin/depmod
  ln -sf ../bin/kmod host/sbin/modprobe
  host/sbin/depmod -b "$PWD/guest" "$ver"
fi
if [[ "${1:-first}" == prepare ]]; then touch .pool-prepared; exit 0; fi
mkdir -p tls rootfs/{bin,sbin,lib,lib64,modules,dev,sys,proc,root,opt,etc,run,tmp,mnt,var/lib,certs,usr/bin,usr/sbin} scratch client/cli-plugins boot/{bin,modules,dev,proc,sys,newroot}
for mod in virtio_pci virtio_blk virtio_net ext4 overlay 9pnet_virtio 9p veth bridge nf_conntrack xt_conntrack br_netfilter iptable_nat; do host/sbin/modprobe -d "$PWD/guest" -S "$ver" --show-depends "$mod"; done | awk '!seen[$0]++' > modlist
awk '$1=="insmod"{print $2}' modlist | while read -r mod;do cp "$mod" boot/modules/;echo "/bin/busybox insmod /modules/$(basename "$mod")";done >boot/modules.sh
for stage in boot rootfs; do cp guest/bin/busybox "$stage/bin/";ln -sf busybox "$stage/bin/sh";done
for file in dockertmp/usr/bin/{containerd,containerd-shim-runc-v2,runc,dockerd,docker-proxy}; do
  cp -p "$file" rootfs/bin/
  (LD_LIBRARY_PATH='' ldd "$file" 2>/dev/null || true) |awk '/=> \// {print $3}' | while read -r lib;do mkdir -p "rootfs$(dirname "$lib")";cp -L "$lib" "rootfs$lib";done
done
cp -L /lib64/ld-linux-x86-64.so.2 rootfs/lib64/
printf 'root:x:0:0:Root:/root:/bin/sh\n' >rootfs/etc/passwd
printf 'root:x:0:\ndocker:x:250:\n' >rootfs/etc/group
printf '127.0.0.1 localhost\n' >rootfs/etc/hosts
printf 'nameserver 127.0.0.1\n' >rootfs/etc/resolv.conf
printf 'NAME=AtlasVM\nID=atlasvm\n' >rootfs/etc/os-release
printf '{"features":{"containerd-snapshotter":false}}\n' >rootfs/etc/docker.json
if [ ! -f tls/ca.pem ];then
 openssl req -x509 -newkey rsa:2048 -days 2 -nodes -keyout tls/ca-key.pem -out tls/ca.pem -subj /CN=AtlasOfflineCA 2>/dev/null
 for role in server client;do
  openssl req -new -newkey rsa:2048 -nodes -keyout tls/$role-key.pem -out tls/$role.csr -subj /CN=atlas-$role 2>/dev/null
  echo "extendedKeyUsage=${role}Auth" >tls/$role.ext
  if [ "$role" = server ];then echo 'subjectAltName=IP:127.0.0.1' >>tls/$role.ext;fi
  openssl x509 -req -in tls/$role.csr -CA tls/ca.pem -CAkey tls/ca-key.pem -CAcreateserial -out tls/$role.pem -days 2 -extfile tls/$role.ext 2>/dev/null
 done
fi
cp tls/{server-key,server,ca}.pem rootfs/certs/
cp tls/ca.pem client/
cp tls/client.pem client/cert.pem
cp tls/client-key.pem client/key.pem
ln -sf "$PWD/dockertmp/usr/libexec/docker/cli-plugins/docker-buildx" client/cli-plugins/docker-buildx
if [ ! -e disk ];then truncate -s 12G disk; /usr/sbin/mkfs.ext4 -F -q -E lazy_itable_init=1,lazy_journal_init=1 disk;fi
cat >boot/init <<'IN'
#!/bin/sh
/bin/busybox --install -s /bin
export PATH=/bin:/sbin:/usr/bin:/usr/sbin
mount -t devtmpfs devtmpfs /dev
mount -t proc proc /proc
mount -t sysfs sysfs /sys
sh /modules.sh
mount -t ext4 /dev/vdb /newroot || { echo "Root mount failed";poweroff -f; }
mount --move /dev /newroot/dev
mount --move /proc /newroot/proc
mount --move /sys /newroot/sys
exec switch_root /newroot /init
IN
cat >rootfs/init <<'IN'
#!/bin/sh
export PATH=/bin:/sbin:/usr/bin:/usr/sbin
export HOME=/root
export GOMAXPROCS=3
/bin/busybox --install -s /bin
mkdir -p /dev/pts /dev/shm /run /var/lib/docker
mount -t devpts devpts /dev/pts
mount -t tmpfs tmpfs /dev/shm
mount -t cgroup2 cgroup2 /sys/fs/cgroup
mount -t tmpfs tmpfs /run
mount --make-rshared /
ip link set lo up
ip link set eth0 up
ip addr add 10.0.2.15/24 dev eth0
mount -t ext4 /dev/vda /var/lib/docker || { echo "Disk failed"; poweroff -f; }
mkdir -p SHARE_PATH
mount -t 9p -o trans=virtio,version=9p2000.L,msize=524288,ro,access=any scratch SHARE_PATH || echo "Scratch mount failed"
echo "Booted Atlas VM"
exec /bin/dockerd --config-file=/etc/docker.json -H tcp://0.0.0.0:2376 --tlsverify --tlscacert=/certs/ca.pem --tlscert=/certs/server.pem --tlskey=/certs/server-key.pem --bridge=none --iptables=false --ip6tables=false --ip-masq=false --ip-forward=false --storage-driver=overlay2 --exec-opt native.cgroupdriver=cgroupfs --log-level=warn
IN
sed -i -e "s|SHARE_PATH|$PWD/scratch|g" -e "s|GOMAXPROCS=3|GOMAXPROCS=$cores|" rootfs/init
chmod 755 rootfs/init boot/init
truncate -s 640M rootdisk
/usr/sbin/mkfs.ext4 -q -F -d rootfs rootdisk
(cd boot; find . -print0 | ../host/bin/cpio --null -o -H newc --owner=0:0) > initrd
if (( pool )); then
  # The host allocates distinct loopback ports before any guest is started.
  port=${ATLAS_VM_PORT:?}
  [[ "$port" =~ ^[0-9]{4,5}$ ]] || exit 2
else
  port=$(python3 -c 'import socket;s=socket.socket();s.bind(("127.0.0.1",0));print(s.getsockname()[1])')
fi
printf 'export DOCKER_HOST=tcp://127.0.0.1:%s DOCKER_CERT_PATH=%s/client DOCKER_CONFIG=%s/client DOCKER_TLS_VERIFY=1 TMPDIR=%s/scratch PATH="%s/dockertmp/usr/bin:$PATH"\n' "$port" "$PWD" "$PWD" "$PWD" "$PWD" > docker.env.tmp
mv docker.env.tmp docker.env
exec host/usr/bin/qemu-system-x86_64 -machine pc,accel=tcg -cpu max -smp "$cores" -m 5120 \
 -nodefaults -display none -monitor none -no-reboot -serial file:vm.log -pidfile vm.pid \
 -L "$PWD/host/usr/share/qemu" -bios "$PWD/host/usr/share/seabios/bios-256k.bin" \
 -kernel "guest/boot/vmlinuz-$ver" -initrd initrd \
 -append 'console=ttyS0 panic=1 quiet init=/init rdinit=/init printk.time=1' \
 -drive if=virtio,file=disk,format=raw,cache=writeback \
 -drive if=virtio,file=rootdisk,format=raw,cache=writeback \
 -netdev "user,id=net0,restrict=on,hostfwd=tcp:127.0.0.1:$port-:2376" -device virtio-net-pci,netdev=net0,romfile= \
 -fsdev "local,id=files,path=$PWD/scratch,security_model=none,readonly=on" -device virtio-9p-pci,fsdev=files,mount_tag=scratch
