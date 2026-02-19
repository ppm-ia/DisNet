(define (script-fu-batch-export askfolder)
    
   (let* ((i (car (gimp-image-list))) 
         (image)) 

    (while (> i 0) 
      (set! image (vector-ref (cadr (gimp-image-list)) (- i 1))) 
      
      (let*((flatLayer (car(gimp-image-get-active-layer image ))))
      (define basefilename (car(reverse(strbreakup(car(strbreakup (car(gimp-image-get-filename image)) ".")) "\\"))))
      (define destination (string-append askfolder "\\" basefilename ".png"))
      (gimp-file-save RUN-NONINTERACTIVE image flatLayer (car (gimp-image-get-filename image)) (car (gimp-image-get-filename image))) 
      (gimp-layer-flatten flatLayer)
      (file-png-save-defaults RUN-NONINTERACTIVE  image flatLayer destination destination))
      
      (gimp-image-clean-all image) 
      (gimp-displays-flush)
      (set! i (- i 1)))) 
    
)

(script-fu-register
    "script-fu-batch-export"
    "Batch mask export. . ."
    "Batch mask export"
    "Fred"
    "copyleft 2021,Fred"
    "2021"
    ""

    SF-DIRNAME "Directory" "/var/tmp/images"
)

(script-fu-menu-register "script-fu-batch-export" "<Image>/Filters")
